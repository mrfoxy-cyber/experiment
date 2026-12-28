"""Train Spatial 35 on the original 28 x 28 images. Support variable image sizes."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import benchmark as b

VARIANTS = {"spatial35_28": "Spatial 35 · 28×28",
            "hidden_28": "Learned hidden · 28×28",
            "joint_28": "Learned hidden + output · 28×28"}


def frame(images):
    """Grayscale ink, 0 background. Keep both spatial dimensions at their input size."""
    x = torch.as_tensor(images).cpu()
    if x.ndim < 2 or min(x.shape[-2:]) < 7 or not x.numel():
        raise ValueError("Expected one or more images at least 7 pixels wide and high")
    x = x.float() / 255 if x.dtype == torch.uint8 else x.float()
    if not ((x >= 0) & (x <= 1)).all():
        raise ValueError("Use uint8 pixels or finite ink fractions in [0,1]")
    return x


def grid(x):
    """Match the project's coverage measurements on arbitrary height and width."""
    flat = x.reshape(-1, *x.shape[-2:])
    values = x.new_zeros((len(flat), 49))
    for i, image in enumerate(flat):
        y, u = torch.where(image >= b.THRESHOLD)
        if not len(y):
            y, u = torch.where(image > 0)
        if len(y):
            crop = image[y.min():y.max()+1, u.min():u.max()+1]
            values[i] = F.adaptive_avg_pool2d(crop[None], (7, 7)).flatten()
    return values.reshape(*x.shape[:-2], 49)


def inputs(images, labels, device):
    x = frame(images)
    return dict(gray=x.to(device), grid=grid(x).to(device),
                y=torch.as_tensor(labels, dtype=torch.long, device=device))


@torch.inference_mode()
def predict(net, images, batch_size=64):
    """Return labels with the leading shape of images. No labels or resizing required."""
    if not isinstance(net, b.Spatial) or not net.base.grayscale:
        raise ValueError("Expected a grayscale Spatial model from benchmark.restore")
    x = frame(images)
    device = next(net.parameters()).device
    net.eval()
    labels = [net(chunk.to(device), grid(chunk).to(device)).argmax(1).cpu()
              for chunk in x.reshape(-1, *x.shape[-2:]).split(batch_size)]
    return torch.cat(labels).reshape(x.shape[:-2])


def train(folder, path, device):
    b.configure(device)
    start = perf_counter()
    prior = b.read(folder / "plan.json")
    if prior["code"] != b.digest(Path(b.__file__)) or b.digest(path) != b.CHECKSUM:
        raise ValueError("Benchmark or dataset changed")
    out = folder / "native"
    out.mkdir(exist_ok=False)
    plan = dict(prior, designs=VARIANTS, input_size=28, native_code=b.digest(Path(__file__)),
                extra_tests=["centered on 40x40 blank frame", "bilinear enlargement to 56x56"])
    b.write(out / "plan.json", plan)
    with np.load(path, allow_pickle=False) as archive:
        x, y = archive["x_train"], archive["y_train"]
    train_set, validation = [inputs(x[i], y[i], device) for i in b.split()]
    rules = [tuple(r) for r in prior["rules"]]
    ref = torch.tensor([[int(v) for v in row] for row in b.read(b.TARGETS)[0]["digits"]],
                       dtype=torch.float32, device=device).reshape(10, 25, 25)
    rows = []
    for key in VARIANTS:
        original = key.removesuffix("_28")
        for seed in b.SEEDS:
            row = b.fit(original, seed, train_set, validation, ref, rules, out, device)
            row.update(kind=key, file="native/"+row["file"])
            b.write(out / f"{original}-{seed}.json", row)
            rows.append(row)
    b.write(out / "selection.json", dict(plan=plan, runs=rows, seconds=perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path, default=b.ARCHIVE)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    train(args.folder, args.archive, args.device)

