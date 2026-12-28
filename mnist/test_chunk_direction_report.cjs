const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

(async () => {
  const out=path.resolve(process.argv[2] || "run/chunk-directions");
  const results=JSON.parse(fs.readFileSync(path.join(out,"results.json"),"utf8"));
  const browser=await chromium.launch({headless:true,channel:process.env.BROWSER_CHANNEL||undefined});
  try {
    const page=await browser.newPage({viewport:{width:1280,height:950}});
    const errors=[];
    page.on("pageerror", e=>errors.push(e.message));
    await page.goto(pathToFileURL(path.join(out,"Report.html")).href);
    await page.waitForSelector("#ranking .winner",{timeout:5000});
    assert.equal(await page.inputValue("#layout"),results.selected.group);
    assert.equal(await page.inputValue("#rule"),results.selected.pool);
    await page.screenshot({path:path.join(out,"Preview.png"),fullPage:true});
    const rows=results.runs.find(r=>r.seed===results.selected.seed).metrics;
    for(const [offset,layout] of [[0,"corners"],[4,"axes"]]){
      await page.selectOption("#layout",layout);
      for(const rule of ["geometric","arithmetic"]){
        await page.selectOption("#rule",rule);
        const key=layout+"_"+rule;
        assert.equal(await page.textContent("#accuracy"),(rows[key].correct/100).toFixed(2)+"%");
        assert.equal(await page.textContent("#top2"),(rows[key].top2/100).toFixed(2)+"%");
        for(const [id,ref] of Object.entries(results.references)){
          await page.fill("#imageId",id);
          await page.locator("#imageId").press("Tab");
          const detail=await page.evaluate(()=>names().map(n=>res[n].map(d=>d.map(t=>t.log))));
          detail.forEach((v,i)=>v.forEach((x,j)=>x.forEach((a,k)=>{
            assert.ok(Math.abs(a-ref[i+offset][j][k])<.001, "Directional score mismatch");
          })));
          assert.equal(+await page.getAttribute("#ranking .winner","data-digit"),await page.evaluate(()=>+data.guesses[key()][id]));
        }
        for(const [filter,field] of [["fixed","fixed"],["lost","lost"]]){
          await page.selectOption("#filter",filter);
          assert.equal(await page.evaluate(()=>chosen.length),results.comparisons[key].baseline[field]);
          await page.click("#next");
          assert.equal(await page.locator("#result.wrong").count(),filter==="lost"?1:0);
        }
        await page.selectOption("#filter","all");
        await page.click("[data-show='3']");
        assert.match(await page.textContent("#forecastTitle"),/3/);
        assert.equal(await page.locator("#forecast canvas").count(),5);
      }
    }
    await page.click("#draw");
    const box=await page.locator("#digit").boundingBox();
    await page.mouse.move(box.x+box.width*.5,box.y+box.height*.16);
    await page.mouse.down();
    await page.mouse.move(box.x+box.width*.5,box.y+box.height*.84,{steps:10});
    await page.mouse.up();
    assert.equal(await page.locator("#ranking .winner").count(),1);
    await page.click("#clear");
    assert.equal(await page.locator("#ranking .winner").count(),0);
    await page.click("#test");
    for(const width of [320,390,768,1024,1280]){
      await page.setViewportSize({width,height:844});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth));
    }
    assert.deepEqual(errors,[]);
    console.log("Directional densities, both combinations, filters, previews, drawing and layouts passed.");
    if(process.argv.includes("--all")){
      const mismatches=await page.evaluate(()=>{
        const differing=[];
        for(let i=0;i<10000;i++){
          ctx.drawImage(atlas,(i%100)*28,Math.floor(i/100)*28,28,28,0,0,28,28);
          const pixels=ctx.getImageData(0,0,28,28).data;
          const g=fitGrid(Uint8Array.from({length:784},(_,j)=>pixels[j*4]));
          for(const [name,dirs] of Object.entries(data.groups)){
            const all=dirs.map(n=>inference(g,n));
            for(const method of ["geometric","arithmetic"]){
              const output=winner(combine(all,method));
              if(output!==+data.guesses[name+"_"+method][i])differing.push([name,method,i]);
            }
          }
        }
        return differing;
      });
      assert.deepEqual(mismatches,[]);
      console.log("All 40,000 combined predictions matched the PyTorch run.");
    }
  } finally { await browser.close(); }
})().catch(err=>{console.error(err);process.exitCode=1;});
