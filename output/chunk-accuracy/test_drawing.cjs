const assert=require("node:assert/strict");

// At the bottom of the page a shorter message used to pull the entire pad down.
async function testMessages(page){
  const view=page.viewportSize();
  for(const width of [320,360,440,540,630,631,770,820,850,1024,1280]){
    await page.setViewportSize({width,height:width<=630?1070:805});
    const sizes=await page.evaluate(async()=>{
      const why=$("reason"),foot=$("note")||$("readers");
      const measure=()=>{
        const {x,y,width,height}=board.getBoundingClientRect();
        return [x,y,width,height,scrollY,document.documentElement.scrollHeight,
                why.offsetHeight,foot.offsetHeight];
      };
      const paint=()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve())));
      why.className="bad";
      why.textContent=$("note")?
        "7 is outside the top four, below 0.1% on strokes and rejected at both sizes. The full digit is still unknown.":
        "8 leads with 99.99998%. That clears the 99.999% cutoff. This answer is wrong.";
      foot.textContent=$("note")?"The two Yes scores are independent and need not sum to 100%.":
        "Network choices are 1, 2, 3. The previous single model chose 2.";
      scrollTo(0,document.documentElement.scrollHeight);
      await paint();
      const fits=[why,foot].every(el=>el.scrollHeight<=el.clientHeight);
      const long=measure();
      why.style.letterSpacing=".12em";
      why.style.wordSpacing=".16em";
      await paint();
      const spaced=measure();
      why.removeAttribute("style");
      clearDrawing();
      await paint();
      return {long,spaced,short:measure(),fits};
    });
    assert.ok(sizes.fits,"Message cut off at "+width);
    assert.deepEqual(sizes.spaced,sizes.long,"Wrapped error moved the pad at "+width);
    assert.deepEqual(sizes.short,sizes.long,"Clearing the error moved the pad at "+width);
  }
  await page.setViewportSize(view);
  await page.evaluate(()=>scrollTo(0,0));
}

// Exercise the pad with the page scrolled partway down, as in a short desktop pane.
async function testDrag(page){
  const view=page.viewportSize();
  await page.setViewportSize({width:820,height:520});
  const pad=page.locator("#digit");
  await pad.evaluate(el=>el.scrollIntoView({block:"center"}));
  const box=await pad.boundingBox();
  const scroll=await page.evaluate(()=>scrollY);
  assert.ok(scroll>100);
  await page.mouse.move(box.x+box.width/2,box.y+30);
  await page.mouse.down();
  assert.deepEqual(await pad.boundingBox(),box,"Pad moved on pointer down");
  await page.mouse.wheel(0,-95);
  await page.mouse.move(box.x+box.width/2,box.y+box.height-30,{steps:10});
  assert.deepEqual(await pad.boundingBox(),box,"Pad moved with a scroll gesture during a stroke");
  assert.equal(await page.evaluate(()=>scrollY),scroll);
  await page.mouse.move(box.x-15,box.y-10,{steps:3});
  assert.deepEqual(await pad.boundingBox(),box,"Pad moved when the pointer left the square");
  await page.mouse.up();
  await page.waitForFunction(()=>pending===null);
  assert.deepEqual(await pad.boundingBox(),box,"Pad moved on release");
  await page.mouse.wheel(0,-95);
  await page.waitForFunction(y=>scrollY<y,scroll,{timeout:1500});
  await page.setViewportSize(view);
  await page.evaluate(()=>{scrollTo(0,0);clearDrawing()});
}

// Both reports share the same freehand canvas. Start and finish on a blank pad.
module.exports=async function testDrawing(page,checkResult){
  const box=await page.locator("#digit").boundingBox();
  const move=(x,y,steps=1)=>page.mouse.move(box.x+box.width*x,box.y+box.height*y,{steps});
  await move(.5,.16);
  await page.mouse.down();
  await move(.5,.84,10);
  assert.deepEqual(await page.evaluate(()=>[
    ctx.getImageData(140,140,1,1).data[3],reading.flat,pending
  ]),[255,true,null],"Ink must appear while the recognizer stays idle");
  await page.mouse.up();
  await page.waitForFunction(()=>!reading.flat&&pending===null,null,{timeout:3000});
  assert.equal(await page.evaluate(()=>reading.guess),1);
  if(checkResult)await checkResult();
  await page.click("#clear");
  const tiered=await page.evaluate(()=>typeof rule!=="undefined"&&rule==="two_view");
  assert.equal(await page.textContent("#answer"),tiered?"Ambiguous":"Unknown");

  await move(.2,.2);
  await page.mouse.down();
  const result=await page.evaluate(()=>{
    const box=board.getBoundingClientRect(),id=pen.id;
    function sample(x,y,pointerId=id){
      return {pointerId,clientX:box.left+x*box.width,clientY:box.top+y*box.height};
    }
    const ink=(x,y)=>ctx.getImageData(x,y,1,1).data[3];
    board.dispatchEvent(new PointerEvent("pointermove",sample(.5,.5,id+1)));
    board.dispatchEvent(new PointerEvent("pointerup",sample(.5,.5,id+1)));
    const curve=new PointerEvent("pointermove",sample(.8,.8));
    curve.getCoalescedEvents=()=>[sample(.2,.8)];
    board.dispatchEvent(curve);
    board.dispatchEvent(new PointerEvent("pointerup",sample(.8,.2)));
    const corners=[ink(56,56),ink(56,224),ink(224,224),ink(224,56)];
    const center=ink(140,140);
    clearDrawing();
    return {corners,center,empty:reading.flat&&pending===null};
  });
  await page.mouse.up();
  assert.deepEqual(result,{corners:[255,255,255,255],center:0,empty:true});

  await move(.5,.5);
  await page.mouse.down();
  const cancelled=await page.evaluate(()=>{
    board.dispatchEvent(new PointerEvent("pointercancel",{pointerId:pen.id}));
    const corner=ctx.getImageData(18,18,1,1).data[3];
    const released=pen===null;
    switchMode(false);
    const stopped=pending===null;
    switchMode(true);
    return {corner,released,stopped};
  });
  await page.mouse.up();
  assert.deepEqual(cancelled,{corner:0,released:true,stopped:true});

  const phone=await page.context().browser().newPage({
    viewport:{width:390,height:844},isMobile:true,hasTouch:true
  });
  try{
    await phone.goto(page.url()+"#draw");
    const pad=phone.locator("#digit.writable");
    await pad.waitFor({timeout:3000});
    await pad.scrollIntoViewIfNeeded();
    const before=await pad.boundingBox();
    await phone.touchscreen.tap(before.x+before.width/2,before.y+before.height/2);
    await phone.waitForFunction(()=>!reading.flat&&pending===null,null,{timeout:3000});
    assert.deepEqual(await pad.boundingBox(),before,"Pad shifted after a touch");
    assert.equal(await phone.evaluate(()=>ctx.getImageData(140,140,1,1).data[3]),255);
  }finally{await phone.close()}
};
module.exports.testPadPosition=async page=>{
  await testDrag(page);
  await testMessages(page);
};
