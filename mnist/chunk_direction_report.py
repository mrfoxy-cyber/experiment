"""Build the standalone four-direction drawing pad and paired test explorer."""
import base64
import json
from pathlib import Path

import numpy as np
import torch

from chunk_direction_train import b, cf, dirs, training, SIGMA
from mnist_images import digits, gray_png


def build(out, archive):
    results = b.read(out/"results.json")
    if (b.digest(archive) != b.CHECKSUM or b.digest(out/"selection.json") != results["selection"]
            or b.digest(out/"scores.npz") != results["scores"]):
        raise ValueError("Changed experiment inputs")
    chosen = results["selected"]
    seed = chosen["seed"]
    metrics = next(r["metrics"] for r in results["runs"] if r["seed"] == seed)
    weights, predictions = {}, {}
    for group, names in dirs.GROUPS.items():
        path = out/f"{group}.pt"
        if results["exports"][group] != b.digest(path):
            raise ValueError("Checkpoint changed")
        model = torch.load(path, weights_only=True, map_location="cpu")
        if (model["seed"] != seed or model["directions"] != names or model["sigma"] != SIGMA
                or model["pool"] != chosen["pools"][group]):
            raise ValueError("Wrong checkpoint")
        for d,w in zip(names, model["tables"], strict=True):
            weights[d] = w.tolist()
    with np.load(archive, allow_pickle=False) as data, np.load(out/"scores.npz") as scores:
        truth = scores["truth"]
        np.testing.assert_array_equal(truth, data["y_test"])
        for key,row in metrics.items():
            labels = scores[f"{seed}_{key}"].argmax(1)
            np.testing.assert_array_equal(np.bincount(10*truth+labels, minlength=100).reshape(10,10),
                                          row["confusion"])
            predictions[key] = digits(labels)
        atlas = data["x_test"].reshape(100,100,28,28).transpose(0,2,1,3).reshape(2800,2800)
    payload = dict(weights=weights, fit=cf.FIT.T.tolist(), gram=cf.GRAM.tolist(), sigma=SIGMA,
                   groups=dirs.GROUPS, indices={d:dirs.indices(d) for d in weights}, truth=digits(truth),
                   selected=chosen, metrics=metrics, control=results["control"], guesses=predictions,
                   comparisons=results["comparisons"])
    html = Path(__file__).with_name("chunk_directions.html.in").read_text(encoding="utf-8")
    page = html.replace("__DATA__",json.dumps(payload,separators=(",",":"),allow_nan=False))
    page = page.replace("__ATLAS__",base64.b64encode(gray_png(atlas)).decode("ascii"))
    (out/"Report.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    args = training.arguments(__doc__)
    build(args.out, args.archive)
