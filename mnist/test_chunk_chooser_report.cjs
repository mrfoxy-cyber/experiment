const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

(async () => {
  const out=path.resolve(process.argv[2] || "run/chunk-chooser");
  const m=JSON.parse(fs.readFileSync(path.join(out,"results.json"),"utf8")).metrics;
  const browser=await chromium.launch({headless:true,channel:process.env.BROWSER_CHANNEL||undefined});
  try {
    const page=await browser.newPage({viewport:{width:1280,height:940}});
    const errors=[];
    page.on("pageerror", e=>errors.push(e.message));
    await page.goto(pathToFileURL(path.join(out,"Report.html")).href);
    await page.waitForSelector("#contributions .part",{timeout:5000});
    await page.screenshot({path:path.join(out,"Preview.png"),fullPage:true});
    assert.equal(await page.textContent("#before"),(m.before/100).toFixed(2)+"%");
    assert.equal(await page.textContent("#after"),(m.correct/100).toFixed(2)+"%");
    assert.equal(await page.textContent("#limit"),(m.reachable/100).toFixed(2)+"%");
    for(const [group,count] of [["fixed",m.fixed],["lost",m.lost],["missed",m.second-m.fixed],["outside",m.count-m.reachable],["switch",m.switches],["wrong",m.count-m.correct]]){
      if(["switch","wrong"].includes(group))await page.selectOption("#filter",group);
      else await page.click('[data-group="'+group+'"]');
      assert.equal(await page.evaluate(()=>chosen.length),count);
      await page.click("#next");
      assert.equal(await page.textContent("#a b"),await page.evaluate(()=>data.first[id]));
      assert.equal(await page.textContent("#b b"),await page.evaluate(()=>data.second[id]));
      assert.equal(await page.textContent(".pick.chosen b"),await page.evaluate(()=>data.final[id]));
      await page.click("#prev");
    }
    await page.click("#draw");
    assert.equal(await page.locator(".pick.chosen").count(),0);
    const box=await page.locator("#digit").boundingBox();
    await page.mouse.move(box.x+box.width*.5,box.y+box.height*.16);
    await page.mouse.down();
    await page.mouse.move(box.x+box.width*.5,box.y+box.height*.84,{steps:10});
    await page.mouse.up();
    assert.equal(await page.locator(".pick.chosen").count(),1);
    console.log("Vertical stroke was read as",await page.textContent(".pick.chosen b"));
    await page.click("#clear");
    assert.equal(await page.locator(".pick.chosen").count(),0);
    await page.click("#test");
    for(const width of [320,390,768,1024,1280]){
      await page.setViewportSize({width,height:844});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth));
    }
    assert.deepEqual(errors,[]);
    console.log("Metrics, filters, switching, drawing and layouts passed.");
    if(process.argv.includes("--all")){
      const mismatches=await page.evaluate(()=>{
        const differing=[];
        for(let i=0;i<10000;i++){
          ctx.drawImage(atlas,(i%100)*28,Math.floor(i/100)*28,28,28,0,0,28,28);
          const pixels=ctx.getImageData(0,0,28,28).data;
          const g=fitGrid(Uint8Array.from({length:784},(_,j)=>pixels[j*4]));
          const {a,b,final}=evaluate(g);
          if(a!==+data.first[i] || b!==+data.second[i] || final!==+data.final[i])differing.push([i,a,b,final]);
        }
        return differing;
      });
      assert.deepEqual(mismatches,[]);
      console.log("All 10,000 live shortlists and final decisions matched PyTorch.");
    }
  } finally { await browser.close(); }
})().catch(err=>{console.error(err);process.exitCode=1;});
