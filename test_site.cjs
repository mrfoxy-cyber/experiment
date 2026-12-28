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
    assert.equal(await page.locator("a.example").count(),9);
    assert.ok(await page.evaluate(()=>[...document.images].every(img=>img.naturalWidth===28)));
    for(const width of [320,390,820,1280]){
      await page.setViewportSize({width,height:844});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    }
    const examples=await page.locator("a.example").evaluateAll(els=>els.map(el=>el.href));
    for(const [i,answer] of ["Ambiguous","Ambiguous","9","Ambiguous","5","7","6","Ambiguous","Ambiguous"].entries()){
      await page.goto(examples[i]);
      await page.waitForSelector("#evidence tr");
      assert.equal(await page.inputValue("#index"),["3073","6011","214","449","8408","0","339","4497","115"][i]);
      assert.equal(await page.textContent("#answer"),answer);
      if(i<2){
        assert.match(await page.textContent("#reason"),/cannot replace/);
        for(const target of [1,2,3,9]){
          await page.locator("#targets button").nth(target).click();
          assert.equal(await page.textContent("#verdict"),"Ambiguous");
          assert.equal(await page.textContent("#answer"),"Ambiguous");
        }
      }
      if(i===3){
        await page.click('#modes button[value="agreement"]');
        assert.equal(await page.textContent("#answer"),"Ambiguous");
        assert.match(await page.textContent("#reason"),/3 and 5 each reached 95%/);
      }
      if(i===4)assert.match(await page.textContent("#reason"),/below 25%.*wrong/);
      if(i===5)assert.match(await page.textContent("#reason"),/Stage 2 was skipped/);
      if(i===6||i===7)assert.match(await page.textContent("#reason"),/at least 99%/);
      if(i===8)assert.match(await page.textContent("#reason"),/Below 75%.*skipped/);
    }
    await page.goto(new URL("reader.html",base).href);
    await page.waitForSelector("#ranking .rank");
    assert.deepEqual(errors,[]);
    console.log("Site entry, pen, touch, scroll, messages, procedure, nine examples and original reader passed.");
  }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
