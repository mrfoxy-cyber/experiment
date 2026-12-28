const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

(async () => {
  const folder = path.resolve(process.argv[2] || "run/chunk-digits");
  const results = JSON.parse(fs.readFileSync(path.join(folder, "results.json"), "utf8"));
  const browser = await chromium.launch({headless:true, channel:process.env.BROWSER_CHANNEL || undefined});
  try {
    const page = await browser.newPage({viewport:{width:1280,height:940}});
    const errors = [];
    page.on("pageerror", e=>errors.push(e.message));
    await page.goto(pathToFileURL(path.join(folder,"Report.html")).href);
    await page.waitForSelector("#track .winner",{timeout:5000});
    assert.equal(await page.inputValue("#layout"), results.chosen.layout);
    assert.equal(await page.locator("#forecasts canvas").count(),11);
    assert.equal(await page.textContent("#forecasts .best figcaption"),"Digit "+await page.getAttribute(".winner","data-digit"));
    await page.screenshot({path:path.join(folder,"Preview.png"),fullPage:true});
    for(const layout of ["rows","neighbors"]){
      await page.selectOption("#layout",layout);
      const seed=results.layouts[layout].seed;
      const metrics=results.runs.find(r=>r.seed===seed && r.layout===layout).metrics;
      for(const rule of ["likelihood","error"]){
        await page.selectOption("#rule",rule);
        assert.equal(await page.textContent("#accuracy"),(metrics[rule].correct/100).toFixed(2)+"%");
        assert.equal(await page.locator("#track .rank[data-digit]").count(),10);
        for(const [id,ref] of Object.entries(results.references[layout])){
          await page.fill("#imageId",id);
          await page.locator("#imageId").press("Tab");
          const measured=await page.evaluate(()=>detail);
          const i=rule==="likelihood"?0:1;
          ref.forEach((v,d)=>v.forEach((vals,k)=>{
            assert.ok(Math.abs(vals[i]-measured[d][k][i])<(i===0?.001:.00002), `Cost mismatch for ${layout}, ${id}, ${d}, ${k}`);
          }));
          const totals=ref.map(r=>r.reduce((s,v)=>s+v[i],0));
          assert.equal(+await page.getAttribute(".rank.winner","data-digit"),totals.indexOf(Math.min(...totals)));
        }
        await page.selectOption("#filter","wrong");
        assert.ok(await page.locator("#result.wrong").count());
        await page.click("#next");
        assert.ok(await page.locator("#result.wrong").count());
        await page.selectOption("#filter","all");
        await page.locator("#step").press("Home");
        assert.equal(await page.inputValue("#step"),"1");
        await page.locator('[data-step="4"]').first().click();
        assert.equal(await page.inputValue("#step"),"4");
        await page.locator("#step").press("End");
      }
    }
    await page.selectOption("#rule","likelihood");
    await page.click('[data-from="4"][data-to="9"]');
    assert.equal(await page.inputValue("#filter"),"cell");
    assert.equal(await page.getAttribute(".winner","data-digit"),"9");
    assert.match(await page.textContent("#result"),/4/);
    await page.click("#draw");
    assert.equal(await page.locator(".winner").count(),0);
    const box=await page.locator("#digit").boundingBox();
    await page.mouse.move(box.x+box.width*.5,box.y+box.height*.16);
    await page.mouse.down();
    await page.mouse.move(box.x+box.width*.5,box.y+box.height*.84,{steps:10});
    await page.mouse.up();
    assert.equal(await page.locator(".winner").count(),1);
    console.log("Hand-drawn vertical stroke recognized as", await page.getAttribute(".winner","data-digit"));
    await page.click("#clear");
    assert.equal(await page.locator(".winner").count(),0);
    await page.click("#test");
    for(const width of [320,390,768,1024,1280]){
      await page.setViewportSize({width,height:844});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth));
    }
    assert.deepEqual(errors,[]);
    console.log("Both layouts and both rules matched PyTorch reference cases. Browser interaction tests passed.");
  } finally { await browser.close(); }
})().catch(err=>{console.error(err);process.exitCode=1;});
