const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

function close(actual, expected, tolerance = 0.0001) {
  assert.equal(actual.length, expected.length);
  actual.forEach((v, i) => assert.ok(Math.abs(v-expected[i]) < tolerance,
    `Mismatch at ${i} in ${actual} vs ${expected}`));
}

(async () => {
  const folder = path.resolve(process.argv[2] || "run/chunk-functions");
  const results = JSON.parse(fs.readFileSync(path.join(folder, "results.json"), "utf8"));
  const browser = await chromium.launch({ headless: true, channel: process.env.BROWSER_CHANNEL || undefined });
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 980 } });
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.goto(pathToFileURL(path.join(folder, "Report.html")).href);
    await page.waitForSelector(".candidate canvas", { timeout: 5000 });
    assert.equal(await page.locator(".candidate").count(), 5);
    assert.equal(await page.locator("#matrix tbody tr").count(), 7);
    assert.equal(await page.locator("#matrix tbody td").count(), 7*14);
    await page.screenshot({path: path.join(folder, "Preview.png"), fullPage: true});
    await page.click("#reveal");
    assert.equal(await page.locator(".candidate small").count(), 5);
    await page.click(".candidate:nth-child(3)");
    assert.equal(await page.textContent("#neuron"), "neuron 3");
    await page.selectOption("#mode", "contrib");
    assert.equal(await page.locator("#matrix tbody tr").count(), 8);
    await page.click("#next");
    assert.equal(await page.inputValue("#imageId"), "7");
    assert.equal(await page.locator(".candidate small").count(), 0);
    await page.click("#prev");
    assert.equal(await page.inputValue("#imageId"), "6");
    for (const ref of results.checks) {
      await page.fill("#imageId", String(Math.floor(ref.index/8)));
      await page.locator("#imageId").press("Tab");
      await page.selectOption("#row", String(1 + Math.floor(ref.index%8/2)));
      await page.selectOption("#col", String(3 + ref.index%2));
      await page.click("#reveal");
      const got = await page.evaluate(() => ({
        p:state.prob, f:state.shapes, actual:observe(state, readPatch(+$("col").value-1, +$("row").value-1)),
        hasImage:[...document.querySelectorAll(".candidate canvas")].every(c => c.getContext("2d").getImageData(0,0,1,1).data[3] === 255)
      }));
      assert.ok(got.hasImage);
      close(got.p,ref.prob);
      close(got.f.flat(),ref.prediction.flat());
      close(got.actual.errors,ref.error);
      close(got.actual.post,ref.responsibility);
    }
    await page.click("#next");
    assert.equal(await page.inputValue("#imageId"), "0");
    await page.setViewportSize({width:390,height:844});
    const box = await page.locator("#digit").boundingBox();
    await page.locator("#digit").click({position:{x:box.width*.625,y:box.height*.375}});
    assert.equal(await page.inputValue("#row"),"2");
    assert.equal(await page.inputValue("#col"),"3");
    await page.click("#reveal");
    for (const width of [320,390,768,1024,1280]) {
      await page.setViewportSize({width,height:844});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth));
    }
    assert.deepEqual(errors,[]);
    console.log("Browser replay matched PyTorch, including posteriors. Controls and layout checks passed.");
  } finally { await browser.close(); }
})().catch(err => {console.error(err); process.exitCode = 1;});
