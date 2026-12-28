"""Pack test digits and the selected 91-weight neurons into an offline explorer."""
import base64
import json
from pathlib import Path

import numpy as np

from chunk_score import load_selected
from chunk_train import arguments, b, cf
from mnist_images import gray_png


def build(out, archive):
    results = b.read(out/"results.json")
    _, best, _ = load_selected(out, archive)
    if (results["selection"] != b.digest(out/"selection.json")
            or results["weights"] != b.digest(out/"weights.json")
            or results["selected"] != best["seed"]):
        raise ValueError("Selected weights or scores changed")
    model = b.read(out/"weights.json")
    if model["tables"] != best["tables"].tolist() or model["sigma"] != best["sigma"]:
        raise ValueError("Model export differs from the validation winner")
    row = next(r for r in results["rows"] if r["seed"] == best["seed"])
    data = dict(model=model, fit=cf.FIT.T.tolist(), gram=cf.GRAM.tolist(), scores=row)
    with np.load(archive, allow_pickle=False) as archive_data:
        digits = archive_data["x_test"].reshape(100, 100, 28, 28)
        atlas = digits.transpose(0, 2, 1, 3).reshape(2800, 2800)
    template = Path(__file__).with_name("chunk_functions.html.in").read_text(encoding="utf-8")
    page = template.replace("__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False))
    page = page.replace("__DIGITS__", base64.b64encode(gray_png(atlas)).decode("ascii"))
    (out/"Report.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    args = arguments(__doc__)
    build(args.out, args.archive)
