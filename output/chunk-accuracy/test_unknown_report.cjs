const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

(async()=>{
  const dir=path.resolve(process.argv[2]||"unknown");
  const results=JSON.parse(fs.readFileSync(path.join(dir,"results.json"),"utf8"));
  const browser=await chromium.launch({headless:true,channel:process.env.BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1280,height:1000}});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    await page.goto(pathToFileURL(path.join(dir,"Report.html")).href);
    await page.waitForSelector("#ranking .rank",{timeout:5000});
    await page.screenshot({path:path.join(dir,"Preview.png"),fullPage:true});
    assert.equal(await page.textContent("#answer"),"Unknown");
    const number=async id=>Number((await page.textContent(id)).replaceAll(",",""));
    for(const [i,row] of results.rows.entries()){
      await page.locator("#cutoffs button").nth(i).click();
      assert.equal(await number("#right"),row.correct);
      assert.equal(await number("#unknown"),row.unknown);
      assert.equal(await number("#wrong"),row.wrong);
      if(row.wrong>0)assert.equal(await page.locator("#reason.bad").count(),1);
    }
    await page.locator("#cutoffs button").nth(2).click();
    for(const [k,n] of [["oldWrong",results.prior_deferred],["oldRight",1162-results.prior_deferred],["forced",55],["accepted",8838]]){
      await page.selectOption("#filter",k);
      assert.equal(await page.evaluate(()=>chosen.length),n);
      await page.click("#next");
      assert.equal(await page.textContent("#answer"),await page.evaluate(()=>data.score[id]>=cutoff?data.guess[id]:"Unknown"));
      await page.click("#prev");
    }
    await page.click("#draw");
    await require("./test_drawing.cjs")(page);
    await require("./test_drawing.cjs").testPadPosition(page);
    await page.click("#test");
    for(const width of [320,390,640,768,1024,1280]){
      await page.setViewportSize({width,height:844});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"Overflow at "+width);
    }
    assert.deepEqual(errors,[]);
    console.log("Cutoffs, filters, drawing, blank canvas and layouts passed.");
    if(process.argv.includes("--all")){
      const differences=await page.evaluate(()=>{
        const diff=[];
        for(let i=0;i<10000;i++){
          const r=read(imageAt(i));
          if(r.guess!==+data.guess[i]||data.cutoffs.some(c=>(r.best>=c)!==(data.score[i]>=c)))diff.push(i);
        }
        return diff;
      });
      assert.deepEqual(differences,[]);
      console.log("All 10,000 browser predictions match for all five cutoffs.");
    }
  }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
