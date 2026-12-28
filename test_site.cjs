const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const drawing=require("./output/chunk-accuracy/test_drawing.cjs");

(async()=>{
  const base=pathToFileURL(path.resolve("docs/index.html")).href;
  const browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL||undefined,headless:true});
  try{
    const page=await browser.newPage({viewport:{width:1280,height:1000}});
    const errors=[];
    page.on("pageerror",err=>errors.push(err.message));
    await page.goto(base);
    await page.waitForSelector("#digit.writable");
    assert.equal(await page.evaluate(()=>rule),"two_view");
    await drawing(page);
    await drawing.testPadPosition(page);
    await page.locator("nav a").first().click();
    const cases=[
      [3073,"Ambiguous"],[6011,"Ambiguous"],[214,"9"],[449,"Ambiguous"],[8408,"5"],
      [0,"7"],[339,"6"],[4497,"Ambiguous"],[115,"Ambiguous"],[844,"8"],[160,"4"],
      [791,"Ambiguous"],[1822,"6"]
    ];
    assert.equal(await page.locator("a.example").count(),cases.length);
    assert.ok(await page.evaluate(()=>[...document.images].every(img=>img.naturalWidth===28)));
    for(const width of [320,390,820,1280]){
      await page.setViewportSize({width,height:844});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    }
    const examples=await page.locator("a.example").evaluateAll(els=>els.map(el=>el.href));
    for(const [i,[image,answer]] of cases.entries()){
      await page.goto(examples[i]);
      await page.waitForSelector("#evidence tr");
      assert.equal(await page.inputValue("#index"),String(image));
      assert.equal(await page.textContent("#answer"),answer);
      if(image===3073||image===6011){
        assert.match(await page.textContent("#reason"),/cannot replace/);
        for(const target of [1,2,3,9]){
          await page.locator("#targets button").nth(target).click();
          assert.equal(await page.textContent("#verdict"),"Ambiguous");
          assert.equal(await page.textContent("#answer"),"Ambiguous");
        }
      }
      if(image===449){
        await page.click('#modes button[value="agreement"]');
        assert.equal(await page.textContent("#answer"),"Ambiguous");
        assert.match(await page.textContent("#reason"),/3 and 5 each reached 95%/);
      }
      if(image===8408)assert.match(await page.textContent("#reason"),/below 95%.*wrong/);
      if(image===0)assert.match(await page.textContent("#reason"),/Stage 2 was skipped/);
      if(image===339||image===4497)assert.match(await page.textContent("#reason"),/at least 99%/);
      if(image===115)assert.match(await page.textContent("#reason"),/Below 75%.*skipped/);
      if([8408,844,160,791,1822].includes(image)){
        assert.match(await page.textContent("#reason"),/56 × 56 view ranks.*below 95%/);
        assert.ok(await page.evaluate(()=>[...$("evidence").rows].every(row=>
          row.cells[2].textContent==="—"&&row.cells[3].textContent.includes("%"))));
      }
      if(image===791)assert.match(await page.textContent("#note"),/9 .*95\.29/);
    }
    await page.goto(new URL("reader.html",base).href);
    await page.waitForSelector("#ranking .rank");
    assert.deepEqual(errors,[]);
    console.log("Site entry, pen, touch, scroll, messages, procedure, all examples and original reader passed.");
  }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
