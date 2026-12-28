"""Bundle the frozen stroke readers and test examples in a standalone HTML file."""
import base64
import json
from pathlib import Path

import numpy as np
import torch

import chunk_unknown as u
from chunk_unknown import b, ca
from mnist_images import digits, gray_png


def encode(x):
    return base64.b64encode(x.detach().cpu().numpy().astype("<f4").tobytes()).decode("ascii")


def head_weights(head):
    # Fold all evaluation-mode batch normalization into adjacent affine layers.
    def affine(norm):
        scale = (norm.running_var.double()+norm.eps).rsqrt()
        if norm.affine:
            scale = scale * norm.weight.double()
        offset = -norm.running_mean.double()*scale
        if norm.affine:
            offset += norm.bias.double()
        return scale, offset
    scale, offset = affine(head[0])
    out = []
    for i in (1,5):
        w = head[i].weight.double()
        s, bias = affine(head[i+1])
        if i == 1:
            bias = bias + (w @ offset)*s
            w = w*scale
        out.append([encode(s[:,None]*w), encode(bias)])
    out.append([encode(head[9].weight), encode(head[9].bias)])
    return out


@torch.no_grad()
def build(out, archive):
    info = b.read(out/"results.json")
    val = b.read(out/"validation.json")
    if (b.digest(archive) != b.CHECKSUM or val["code"] != b.digest(Path(u.__file__))
            or val["selection"] != b.digest(u.SOURCE/"selection.json")
            or b.digest(out/"validation.json") != info["validation"]
            or b.digest(out/"predictions.npz") != info["predictions"]):
        raise ValueError("Changed inputs or results")
    model = u.load()
    with np.load(archive, allow_pickle=False) as data, np.load(out/"predictions.npz") as p:
        truth, score, guess = p["truth"], p["score"], p["guess"]
        np.testing.assert_array_equal(data["y_test"], truth)
        replay = u.summarize(torch.from_numpy(p["probabilities"]), torch.from_numpy(truth))
        if replay != info["rows"]:
            raise ValueError("Saved probabilities disagree with counts")
        atlas = data["x_test"].reshape(100,100,28,28).transpose(0,2,1,3).reshape(2800,2800)
        wrong = np.flatnonzero(guess != truth)
        start = int(wrong[score[wrong].argmax()]) if len(wrong) else 0
        payload = dict(truth=digits(truth), previous=digits(p["previous"]), guess=digits(guess),
                       score=score.tolist(), start=start, cutoff=info["default"],
                       cutoffs=[row["cutoff"] for row in info["rows"]],
                       matrix=encode(model.measure.matrix.T), seeds=list(b.SEEDS),
                       heads=[head_weights(head) for head in model.heads])
    template = Path(__file__).with_name("unknown.html.in").read_text(encoding="utf-8")
    page = template.replace("__DATA__",json.dumps(payload,separators=(",",":"),allow_nan=False))
    page = page.replace("__ATLAS__",base64.b64encode(gray_png(atlas)).decode("ascii"))
    (out/"Report.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    args = ca.arguments()
    b.configure("cpu")
    build(args.out, args.archive)
