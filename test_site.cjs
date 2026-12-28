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
    assert.equal(await page.evaluate(()=>rule),"agreement");
    await drawing(page);
    await drawing.testPadPosition(page);
    await page.locator("nav a").first().click();
    assert.equal(await page.locator("a.example").count(),4);
    assert.ok(await page.evaluate(()=>[...document.images].every(img=>img.naturalWidth===28)));
    for(const width of [320,390,820,1280]){
      await page.setViewportSize({width,height:844});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    }
    const examples=await page.locator("a.example").evaluateAll(els=>els.map(el=>el.href));
    for(const [i,answer] of ["9","Ambiguous","Ambiguous","5"].entries()){
      await page.goto(examples[i]);
      await page.waitForSelector("#evidence tr");
      assert.equal(await page.inputValue("#index"),["214","449","6576","8408"][i]);
      assert.equal(await page.textContent("#answer"),answer);
      await page.click('#modes button[value="agreement"]');
      const expected=answer==="Ambiguous"?"Ambiguous":"Unknown";
      assert.equal(await page.textContent("#answer"),expected);
      assert.equal(await page.textContent("#verdict"),expected);
      if(i===0)assert.match(await page.textContent("#reason"),/highest stroke score/);
      if(i===1)assert.match(await page.textContent("#reason"),/3 and 5 each reached 95%/);
    }
    await page.goto(new URL("reader.html",base).href);
    await page.waitForSelector("#ranking .rank");
    assert.deepEqual(errors,[]);
    console.log("Site entry, pen, touch, scroll, messages, procedure, four examples and original reader passed.");
  }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
