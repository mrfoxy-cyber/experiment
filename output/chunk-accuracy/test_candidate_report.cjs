const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {chromium}=require("playwright");

(async()=>{
  const dir=path.resolve(process.argv[2]||"verify");
  const results=JSON.parse(fs.readFileSync(path.join(dir,"results.json"),"utf8"));
  const checks=JSON.parse(fs.readFileSync(path.join(dir,"cascade.json"),"utf8"));
  const current=JSON.parse(fs.readFileSync(path.join(dir,"two_view.json"),"utf8"));
  const browser=await chromium.launch({headless:true,channel:process.env.BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1280,height:1000}});
    const errors=[];
    page.on("pageerror",err=>errors.push(err.message));
    await page.goto(pathToFileURL(path.join(dir,"Report.html")).href);
    await page.waitForSelector("#evidence tr",{timeout:5000});
    await page.screenshot({path:path.join(dir,"Preview.png"),fullPage:true});
    const ask=i=>page.locator("#targets button").nth(i).click();
    assert.equal(await page.textContent("#verdict"),"Yes");
    const leading=Number(await page.textContent("#answer"));
    await ask((leading+1)%10);
    assert.equal(await page.textContent("#verdict"),"No");
    const number=async id=>Number((await page.textContent(id)).replaceAll(",",""));
    assert.equal(await page.evaluate(()=>rule),"two_view");
    assert.equal(await number("#right"),current.stages.overall.correct);
    assert.equal(await number("#unknown"),current.stages.overall.unknown);
    assert.equal(await number("#ambiguous"),current.stages.overall.ambiguous);
    assert.deepEqual(await page.evaluate(()=>[groups.direct.length,groups.high.length,groups.standard.length,
      groups.strictVotes.length,groups.low.length,groups.referred.length,groups.second.length]),
      [8838,701,301,81,79,1083,514]);
    assert.deepEqual(await page.evaluate(()=>[groups.dual.length,groups.strong.includes(160),
      groups.dual.includes(791),groups.dual.includes(8408)]),[196,true,true,false]);
    await page.selectOption("#filter","rivals");
    assert.equal(await page.textContent("#answer"),"Ambiguous");
    assert.match(await page.textContent("#reason"),/cannot replace/);
    await page.selectOption("#filter","direct");
    assert.match(await page.textContent("#reason"),/Stage 2 was skipped/);
    assert.deepEqual(await page.evaluate(()=>{
      const r={guess:1,best:.99901,order:[1,2,3,4]};
      const a=choose(r,null,"two_view");
      r.best=.90;
      const v=[Array(10).fill(0),Array(10).fill(0)];
      v[0][2]=v[1][2]=.99;
      const b=choose(r,v,"two_view");
      v[0][2]=v[1][2]=.05;
      v[0][1]=v[1][1]=.50;
      const c=choose(r,v,"two_view");
      v[1][9]=.050001;
      const d=choose(r,v,"two_view");
      v[1][9]=0;v[1][1]=.499999;
      return [a,b,c,d,choose(r,v,"two_view")];
    }),[1,-2,1,-2,-2]);
    assert.deepEqual(await page.evaluate(()=>{
      const decide=(best,score,rival=0)=>{
        const votes=[Array(10).fill(0),Array(10).fill(0)];
        votes[0][1]=.99;votes[1][1]=score;votes[0][9]=rival;
        return choose({guess:1,best,order:[1,2,3,4]},score===null?null:votes,"two_view");
      };
      return [decide(.749999,null),decide(.75,.20,.099),decide(.75,.20,.099001),
        decide(.899999,.99,.25),decide(.899999,.01),decide(.90,.98),decide(.999,0)];
    }),[-2,1,-2,-2,1,1,-2]);
    assert.deepEqual(await page.evaluate(()=>{
      const decide=(best,score,rival)=>{
        const votes=[Array(10).fill(0),Array(10).fill(0)];
        votes[0][9]=.999;votes[1][1]=score;votes[1][9]=rival;
        return choose({guess:1,best,order:[1,2,3,4]},votes,"two_view");
      };
      return [decide(.989999,.4,.04),decide(.99,.4,.04),decide(.999,.4,.03999),
        decide(.99,.4,.040001),decide(.99,.42,.42),decide(.99,.42,.43),decide(.99,.42,.99)];
    }),[-2,1,1,-2,-2,-2,-2]);
    assert.deepEqual(await page.evaluate(()=>{
      const decide=(best,a,b)=>{
        const votes=[a,b].map(score=>{
          const v=Array(10).fill(0);v[1]=score;v[8]=.999;return v;
        });
        return choose({guess:1,best,order:[1,2,3,4]},votes,"two_view");
      };
      return [decide(.95,.999,.999),decide(.950001,.990001,.990001),decide(.98,.99,.999),
        decide(.98,.999,.99),decide(.99,.990001,.990001),decide(.999,.99,.999)];
    }),[-2,1,-2,-2,1,-2]);
    assert.deepEqual(await page.evaluate(()=>{
      switchMode(true);
      const original=detector,calls=[];
      detector=(net,img,n,grid)=>{calls.push(n);return original(net,img,n,grid)};
      try{
        reading=readDrawing(imageAt(844));
        const check=mode=>{
          rule=mode;display();
          return [$("answer").textContent,$("evidence").rows[0].cells[2].textContent==="—",calls.length];
        };
        const states=[check("two_view"),check("agreement"),check("two_view")];
        reading=readDrawing(imageAt(160));
        states.push(check("two_view"));
        reading=readDrawing(imageAt(1292));
        states.push(check("two_view"));
        return [states,calls.every((n,i)=>n===(i%20<10?56:28))];
      }finally{
        detector=original;rule="two_view";switchMode(false);
      }
    }),[[["8",true,10],["Unknown",false,20],["8",true,20],["4",false,40],["Ambiguous",false,60]],true]);
    await page.selectOption("#filter","all");
    await page.click('#modes button[value="cascade"]');
    const stats=checks.stages;
    for(const [id,key] of [["#right","correct"],["#wrong","wrong"],["#unknown","unknown"]]){
      assert.equal(await number(id),stats.overall[key]);
    }
    assert.equal(await page.evaluate(()=>groups.referred.length),stats.forwarded);
    assert.equal(await page.evaluate(()=>groups.second.length),stats.second.answered);
    assert.equal(await number("#ambiguous"),stats.overall.ambiguous);
    await page.selectOption("#filter","ambiguous");
    assert.equal(await page.textContent("#answer"),"Ambiguous");
    await page.selectOption("#filter","direct");
    assert.match(await page.textContent("#reason"),/Stage 2 was skipped/);
    await page.selectOption("#filter","second");
    assert.match(await page.textContent("#reason"),/reached 99%/);
    await page.selectOption("#filter","unknown");
    assert.equal(await page.textContent("#answer"),"Unknown");
    assert.equal(await page.textContent("#verdict"),"Unknown");
    await page.selectOption("#filter","all");
    const boundary=await page.evaluate(()=>{
      const r={guess:4,best:.99,order:[4,7,9,0]};
      const a=choose(r,null,"cascade");
      r.best=.989999;
      const det=[Array(10).fill(0),Array(10).fill(0)];
      det[0][7]=det[1][7]=.99;
      const b=choose(r,det,"cascade");
      det[1][7]=.989999;
      const c=choose(r,det,"cascade");
      det[1][7]=det[0][4]=.99;
      return [a,b,c,choose(r,det,"cascade")];
    });
    assert.deepEqual(boundary,[4,7,-1,-2]);
    const agreement=JSON.parse(fs.readFileSync(path.join(dir,"agreement.json"),"utf8"));
    await page.click('#modes button[value="agreement"]');
    assert.equal(await number("#ambiguous"),agreement.test.ambiguous);
    await page.locator("#index").fill("449");
    await page.locator("#index").press("Enter");
    assert.equal(await page.textContent("#answer"),"Ambiguous");
    assert.match(await page.textContent("#reason"),/3 and 5 each reached 95%/);
    for(const [id,key] of [["#right","correct"],["#wrong","wrong"],["#unknown","unknown"]]){
      assert.equal(await number(id),agreement.test[key]);
    }
    assert.deepEqual(await page.evaluate(()=>{
      const r={guess:4,best:1,order:[4,7,9,0]};
      const det=[Array(10).fill(0),Array(10).fill(0)];
      det[0][4]=det[1][4]=.99;
      const clear=choose(r,det,"agreement");
      det[1][2]=.5;
      const disputed=choose(r,det,"agreement");
      return [clear,disputed,checkDigit(r,det,disputed,2,"agreement")];
    }),[4,-1,"Unknown"]);
    for(const name of ["original","override","confirmed","strict"]){
      await page.click('#modes button[value="'+name+'"]');
      const row=results.rows[name];
      assert.equal(await number("#right"),row.correct);
      assert.equal(await number("#wrong"),row.wrong);
      assert.equal(await number("#unknown"),row.unknown);
      assert.equal(await page.evaluate(()=>groups.added.length),row.added);
    }
    await page.selectOption("#filter","conflict");
    assert.equal(await page.textContent("#answer"),"Unknown");
    await page.click("#next");
    await page.locator("#index").fill("6576");
    await page.locator("#index").press("Enter");
    await ask(7);
    assert.equal(await page.textContent("#verdict"),"Unknown");
    await ask(0);
    assert.equal(await page.textContent("#verdict"),"No");
    await page.click('#modes button[value="cascade"]');
    assert.equal(await page.textContent("#verdict"),"Ambiguous");
    await page.click("#draw");
    assert.equal(await page.textContent("#verdict"),"Unknown");
    await page.evaluate(()=>{
      window.padPositions=[];
      window.trackPad=()=>{
        const {x,y,width,height}=document.getElementById("digit").getBoundingClientRect();
        window.padPositions.push([x,y,width,height,scrollY]);
        window.trackFrame=requestAnimationFrame(window.trackPad);
      };
      window.trackPad();
    });
    await require("./test_drawing.cjs")(page,async()=>{
      await ask(1);
      assert.equal(await page.textContent("#verdict"),"Yes");
      assert.ok(await page.evaluate(()=>reading.best>=data.cutoff?!reading.det:reading.det.flat().every(Number.isFinite)));
    });
    const positions=await page.evaluate(()=>{
      cancelAnimationFrame(window.trackFrame);
      return window.padPositions;
    });
    assert.ok(positions.length>1);
    for(const frame of positions)assert.deepEqual(frame,positions[0],"Pad moved during a pointer stroke");
    await require("./test_drawing.cjs").testPadPosition(page);
    await page.click("#test");
    for(const width of [320,390,530,630,631,670,768,820,950,1024,1280]){
      await page.setViewportSize({width,height:844});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"Overflow at "+width);
      const shift=await page.evaluate(()=>{
        $("filter").value="all";
        rule="cascade";id=214;target=9;refresh();
        scrollTo(0,document.documentElement.scrollHeight);
        const position=()=>{
          const pad=board.getBoundingClientRect();
          return [pad.x,pad.y,pad.width,pad.height,$("targets").getBoundingClientRect().y,
                  document.documentElement.scrollHeight,scrollY];
        };
        const before=position(), states=[];
        for(const mode of Object.keys(rules)){
          rule=mode;refresh();
          for(const image of [6,214,6576,8408,339,4497,115,844,160]){
            id=image;
            for(const digit of [0,+data.first[id]]){
              target=digit;display();states.push(position());
            }
          }
        }
        switchMode(true);states.push(position());
        for(const image of [214,6576,6]){
          reading=readDrawing(imageAt(image));display();states.push(position());
        }
        clearDrawing();states.push(position());
        switchMode(false);
        return Math.max(...states.flatMap(row=>row.map((v,i)=>Math.abs(v-before[i]))));
      });
      assert.equal(shift,0,"Pad or page shifted at "+width+"px");
    }
    const maxDiff=await page.evaluate(()=>{
      let diff=0;
      const indices=[data.start,6576,1901,8408,...Array.from({length:48},(_,i)=>i*203)];
      for(const i of indices){
        const x=imageAt(i),predicted=detect(x),reference=stored(i);
        for(let v=0;v<2;v++)for(let d=0;d<10;d++){
          diff=Math.max(diff,Math.abs(predicted[v][d]-reference[v][d]));
        }
      }
      return diff;
    });
    console.log("52 live detector checks, largest difference",maxDiff);
    assert.ok(maxDiff<.00005);
    assert.deepEqual(errors,[]);
    console.log("Questions, modes, conflict filters, drawing and layouts passed.");
    if(process.argv.includes("--all")){
      const result=await page.evaluate(()=>{
        const counts={yes:0,no:0,unknown:0,ambiguous:0,false_yes:0,false_no:0},errors=[];
        for(let i=0;i<10000;i++){
          const r=read(imageAt(i)),v=stored(i);
          for(const [key,expected] of Object.entries(data.choices)){
            const pick=choose(r,v,key);
            if((pick===AMBIGUOUS?"?":pick<0?"-":String(pick))!==expected[i])errors.push([key,i]);
          }
          const selection=choose(r,v,data.mode);
          if(selection>=0&&selection!==r.guess)errors.push(["changed stroke winner",i]);
          for(let d=0;d<10;d++){
            const response=checkDigit(r,v,selection,d);
            counts[response.toLowerCase()]++;
            if(response==="Yes"&&d!==+data.truth[i])counts.false_yes++;
            if(response==="No"&&d===+data.truth[i])counts.false_no++;
          }
        }
        return {counts,errors};
      });
      assert.deepEqual(result.errors,[]);
      assert.deepEqual(result.counts,current.counts);
      console.log("All 70,000 readings and totals for 100,000 questions matched. No changed winners.");
    }
  }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
