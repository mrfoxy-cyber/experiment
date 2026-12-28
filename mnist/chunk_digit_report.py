"""Create a standalone ten-network recognizer for MNIST examples and new drawings."""
import base64
import json
from pathlib import Path

import numpy as np
import torch

from chunk_digits import b, cf, training, RULES
from mnist_images import digits, gray_png


def build(out, archive):
    results = b.read(out/"results.json")
    record = b.read(out/"selection.json")
    if (b.digest(archive) != b.CHECKSUM or results["selection"] != b.digest(out/"selection.json")
            or results["scores"] != b.digest(out/"scores.npz")):
        raise ValueError("Changed inputs or scores")
    payload = dict(chosen=results["chosen"], views={}, fit=cf.FIT.T.tolist(), gram=cf.GRAM.tolist())
    with np.load(archive, allow_pickle=False) as data, np.load(out/"scores.npz", allow_pickle=False) as pred:
        y = pred["truth"]
        np.testing.assert_array_equal(y, data["y_test"])
        payload["truth"] = digits(y)
        atlas = data["x_test"].reshape(100, 100, 28, 28).transpose(0, 2, 1, 3).reshape(2800, 2800)
        for layout, info in results["layouts"].items():
            seed = info["seed"]
            def match(rows):
                return next(r for r in rows if r["layout"] == layout and r["seed"] == seed)
            source = match(record["runs"])
            if b.digest(out/source["file"]) != source["sha256"]:
                raise ValueError("Changed predictor")
            model = torch.load(out/source["file"], weights_only=True, map_location="cpu")
            metrics = match(results["runs"])["metrics"]
            guesses = {}
            for i, rule in enumerate(RULES):
                got = pred[f"{layout}_{seed}"][:, :, i].argmin(1)
                matrix = np.bincount(y*10+got, minlength=100).reshape(10,10)
                np.testing.assert_array_equal(matrix, metrics[rule]["confusion"])
                guesses[rule] = digits(got)
            payload["views"][layout] = dict(seed=seed, sigma=model["sigma"], tables=model["tables"].tolist(),
                metrics=metrics, guesses=guesses, progress=results["progress"][layout])
    page = Path(__file__).with_name("chunk_digits.html.in").read_text(encoding="utf-8")
    page = page.replace("__DATA__", json.dumps(payload, separators=(",", ":"), allow_nan=False))
    page = page.replace("__ATLAS__", base64.b64encode(gray_png(atlas)).decode("ascii"))
    (out/"Report.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    args = training.arguments(__doc__)
    build(args.out, args.archive)
