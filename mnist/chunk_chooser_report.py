"""Generate the offline two-choice drawing pad and test-image explorer."""
import base64
import json
from pathlib import Path

import numpy as np
import torch

from chunk_chooser_train import b, cc, training
from mnist_images import digits, gray_png


def build(out, archive):
    results = b.read(out/"results.json")
    if (b.digest(archive) != b.CHECKSUM or b.digest(out/"selection.json") != results["selection"]
            or b.digest(out/"predictions.npz") != results["predictions"]
            or b.digest(out/"chooser.pt") != results["model"]):
        raise ValueError("Changed weights or evaluation files")
    model = torch.load(out/"chooser.pt", weights_only=True, map_location="cpu")
    first = model["first"]
    weights = {d:w.tolist() for d,w in zip(first["directions"], first["tables"], strict=True)}
    state = {k:v.tolist() for k,v in model["chooser"].items()}
    with np.load(archive, allow_pickle=False) as data, np.load(out/"predictions.npz") as scores:
        truth = scores["truth"]
        np.testing.assert_array_equal(truth, data["y_test"])
        a, d = scores["pair"].T
        final = np.where(scores["shape"]+scores["evidence"] >= 0, a, d)
        np.testing.assert_array_equal(final, scores["prediction"])
        if int((truth == final).sum()) != results["metrics"]["correct"]:
            raise ValueError("Test count mismatch")
        start = int(np.flatnonzero((a != truth) & (final == truth))[0])
        atlas = data["x_test"].reshape(100, 100, 28, 28).transpose(0, 2, 1, 3).reshape(2800, 2800)
        payload = dict(chooser=state, weights=weights, fit=cc.cf.FIT.T.tolist(),
                       gram=cc.cf.GRAM.tolist(), transform=cc.cf.L.T.tolist(), sigma=first["sigma"],
                       indices={d:cc.dirs.indices(d) for d in weights}, start=start,
                       truth=digits(truth), first=digits(a), second=digits(d), final=digits(final),
                       metrics=results["metrics"], method=model["method"], seed=model["seed"])
    template = Path(__file__).with_name("chunk_chooser.html.in").read_text(encoding="utf-8")
    page = template.replace("__DATA__",json.dumps(payload,separators=(",",":"),allow_nan=False))
    page = page.replace("__ATLAS__",base64.b64encode(gray_png(atlas)).decode("ascii"))
    (out/"Report.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    args = training.arguments(__doc__)
    build(args.out, args.archive)
