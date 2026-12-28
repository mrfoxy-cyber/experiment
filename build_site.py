"""Publish only the standalone viewers, notes and result summaries under docs/."""
from pathlib import Path
from shutil import copyfile
import numpy as np
from mnist.mnist_images import gray_png

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "output" / "chunk-accuracy"
SITE = ROOT / "docs"
REPO = "https://github.com/mrfoxy-cyber/experiment"


def viewer(folder, filename):
    text = (LAB / folder / "Report.html").read_text(encoding="utf-8")
    head, script = text.split("<script>", 1)
    head = head.replace('href="../README.md"', f'href="{REPO}/tree/main/output/chunk-accuracy"')
    head = head.replace('href="../unknown/Report.html"', 'href="reader.html"')
    head = head.replace('href="results.json"', f'href="{folder}-results.json"')
    other = '<a href="index.html">Two-stage reader</a>' if folder == "unknown" else ''
    nav = f'<nav>{other}<a href="procedure.html">Procedure</a><a href="{REPO}">GitHub</a></nav>'
    head = head.replace('<div class="brand">', '<header><div class="brand">', 1)
    head = head.replace('</span></div>', '</span></div>' + nav + '</header>', 1)
    head = head.replace('</style>', """
header,nav{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
nav{gap:20px;font-size:14px;font-weight:600}nav a{text-underline-offset:4px}
@media(max-width:480px){.brand span{font-size:10px;letter-spacing:.5px}nav{gap:14px}}
</style>""")
    if folder == "verify":
        # Enter the freehand view by default. Keep a direct link to the test set.
        before = 'if(location.hash==="#draw")switchMode(true);'
        if before not in script:
            raise ValueError("Drawing startup changed. Check the site entry point.")
        script = script.replace(before, """
  const example = new URLSearchParams(location.search).get("image");
  if(example!==null && /^\\d{1,4}$/.test(example)){
    id=Number(example);
    target=Number(data.truth[id]);
    display();
  }else if(location.hash!=="#test"){
    switchMode(true);
  }""", 1)
    (SITE / filename).write_text(head + "<script>" + script, encoding="utf-8", newline="\n")
    copyfile(LAB / folder / "results.json", SITE / f"{folder}-results.json")


if __name__ == "__main__":
    SITE.mkdir(exist_ok=True)
    viewer("verify", "index.html")
    viewer("unknown", "reader.html")
    copyfile(LAB / "verify/cascade.json", SITE / "cascade.json")
    copyfile(LAB / "verify/agreement.json", SITE / "agreement.json")
    copyfile(LAB / "verify/two_view.json", SITE / "two_view.json")
    with np.load(ROOT / "data/mnist.npz", allow_pickle=False) as archive:
        images = archive["x_test"]
        for i in (0, 115, 160, 214, 339, 449, 542, 791, 844, 1292, 1737, 1822, 1901, 3073, 4497, 6011, 8408):
            (SITE / f"digit-{i}.png").write_bytes(gray_png(images[i]))
    (SITE / ".nojekyll").touch()
