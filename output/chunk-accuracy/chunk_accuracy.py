"""Fit ten-way classifiers to fixed measurements of MNIST quadratic surfaces."""
import argparse
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mnist"))
import benchmark as b
import chunk_functions as cf

METHODS = ("strokes", "tiles", "overlap", "cnn")
EPOCHS, BATCH = 48, 500


def directions():
    """Linear maps of [1,x,y,xx,xy,yy] coefficients to directional derivatives."""
    angle = torch.arange(8, dtype=torch.float64) * math.pi/4
    c, s = angle.cos(), angle.sin()
    zero = torch.zeros_like(c)
    slope = torch.stack((zero, c, s, c, (c+s)/2, s))
    bend = torch.stack((zero, zero, zero, 2*c*c, 2*c*s, 2*s*s))[:, :4]
    return torch.cat((slope, bend, -bend), 1)


class Measure(nn.Module):
    """All image measurements are fixed. Only the subsequent classifier learns."""
    def __init__(self, method):
        super().__init__()
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        # Compose the 7x7 least-squares fit with the desired linear measurements.
        projection = directions() if method == "strokes" else cf.L
        self.register_buffer("matrix", (cf.FIT @ projection).float())

    def forward(self, x):
        if self.method == "cnn":
            return F.interpolate(x[:, None], (25,25), mode="bilinear",
                                 align_corners=False, antialias=True)
        step = {"tiles": 7, "overlap": 3, "strokes": 1}[self.method]
        fits = x.unfold(1,7,step).unfold(2,7,step).flatten(-2) @ self.matrix
        if self.method != "strokes":
            return fits.flatten(1)
        # A slope of magnitude r contributes r * max(cos(angle), 0)^3.
        # The four unsigned curvature axes each have a separate sign channel.
        slope, bend = fits.split(8, -1)
        norm2 = slope[..., :1].square() + slope[..., 2:3].square()
        votes = torch.cat((slope.relu().pow(3)/(norm2 + 1e-6), bend.relu()), -1)
        cells = F.avg_pool2d(votes.permute(0,3,1,2), 4, stride=3)
        return cells.flatten(1).sqrt()


def classifier(method):
    if method == "cnn":
        return b.build("cnn", None)
    width = {"tiles": 96, "overlap": 384, "strokes": 784}[method]
    return nn.Sequential(nn.BatchNorm1d(width, affine=False),
                         nn.Linear(width, 256, bias=False), nn.BatchNorm1d(256),
                         nn.SiLU(), nn.Dropout(.30),
                         nn.Linear(256,128, bias=False), nn.BatchNorm1d(128),
                         nn.SiLU(), nn.Dropout(.20), nn.Linear(128,10))


def augment(x, rng):
    """Keep 20% clean. Apply small affine and smooth local shifts to the rest."""
    def random(*shape):
        return 2*torch.rand(*shape, generator=rng, device=x.device)-1
    n = len(x)
    dx, dy, angle, shear, sx, sy, keep = random(7, n)
    c, s = (angle*.22).cos(), (angle*.22).sin()
    theta = torch.stack((c+sx*.12, s+.18*shear, dx*.10,
                         -s, c+sy*.12, dy*.10), 1).view(-1,2,3)
    grid = F.affine_grid(theta, (n,1,28,28), align_corners=False)
    shift = F.interpolate(random(n,2,4,4), (28,28), mode="bicubic", align_corners=False)
    grid = grid + shift.permute(0,2,3,1)*.055
    warped = F.grid_sample(x[:,None], grid, align_corners=False)[:,0]
    return torch.where(keep[:,None,None] < -.6, x, warped)


def development(archive, device):
    if b.digest(archive) != b.CHECKSUM:
        raise ValueError("Expected the project MNIST archive")
    with np.load(archive, allow_pickle=False) as data:
        x = torch.as_tensor(data["x_train"], device=device).float()/255
        y = torch.as_tensor(data["y_train"], device=device).long()
    return [(x[ids], y[ids]) for ids in b.split()]


def rank(row):
    return row["correct"], -row["loss"], -row["epoch"]


@torch.no_grad()
def logits(net, x):
    net.eval()
    return torch.cat([net(batch) for batch in x.split(BATCH)])


def metrics(scores, y, epoch):
    loss = float(F.cross_entropy(scores, y))
    if not math.isfinite(loss):
        raise ArithmeticError("Nonfinite loss")
    return dict(epoch=epoch, correct=int((scores.argmax(1) == y).sum()), loss=loss)


def fit(method, seed, train, valid, out):
    x, y = train
    vx, vy = valid
    torch.manual_seed(seed)
    view_rng = torch.Generator(device=x.device).manual_seed(seed+10000)
    order_rng = torch.Generator(device=x.device).manual_seed(seed)
    measure = Measure(method).to(x.device)
    net = classifier(method).to(x.device)
    optimizer = torch.optim.AdamW(net.parameters(), fused=x.is_cuda)
    start = perf_counter()
    features = logits(measure, vx)
    best, history = None, []
    for epoch in range(1, EPOCHS+1):
        decay = .5+.5*math.cos(math.pi*(epoch-1)/(EPOCHS-1))
        optimizer.param_groups[0]["lr"] = .00012 + .00388*decay
        net.train()
        order = torch.randperm(len(x), device=x.device, generator=order_rng)
        for block in order.split(10*BATCH):
            warped = augment(x[block], view_rng)
            for images, ids in zip(warped.split(BATCH), block.split(BATCH), strict=True):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(measure(images)), y[ids])
                loss.backward()
                optimizer.step()
        row = metrics(logits(net, features), vy, epoch)
        history.append(row)
        if best is None or rank(row) > rank(best):
            best = row
            weights = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if epoch % 8 == 0:
            print(method, seed, epoch, row["correct"], "best", best["correct"],
                  round(perf_counter()-start,1), "s", flush=True)
    path = out / f"{method}-{seed}.pt"
    with path.open("xb") as file:
        torch.save(dict(method=method, seed=seed, epoch=best["epoch"], weights=weights), file)
    record = dict(method=method, seed=seed, file=path.name, sha256=b.digest(path),
                  parameters=sum(p.numel() for p in net.parameters()), history=history,
                  selected=best, seconds=round(perf_counter()-start,2))
    b.write(path.with_suffix(".json"), record)
    return record


def restore(path, device="cpu"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    net = classifier(state["method"])
    net.load_state_dict(state["weights"])
    return nn.Sequential(Measure(state["method"]), net).to(device).eval()


def predict(net, images):
    """Classify a batch of MNIST-style 28x28 byte images, with light ink on black."""
    x = torch.as_tensor(images, device=next(net.parameters()).device)
    if x.dtype != torch.uint8 or x.ndim != 3 or x.shape[1:] != (28,28):
        raise ValueError("Expected a batch of 28 x 28 byte images")
    return logits(net, x.float()/255).argmax(1)


def plan():
    return dict(methods=list(METHODS), seeds=list(b.SEEDS), epochs=EPOCHS, batch=BATCH,
                archive=b.CHECKSUM, split=b.SPLIT_SEED,
                code=[b.digest(Path(p)) for p in (__file__, cf.__file__, b.__file__)])


def select(runs):
    return {m:max((r for r in runs if r["method"] == m),
                  key=lambda r: rank(r["selected"]))["file"] for m in METHODS}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path, default=b.ARCHIVE)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return p.parse_args()


def train(out, archive, device):
    b.configure(device)
    tr, va = development(archive, device)
    out.mkdir(parents=True, exist_ok=False)
    b.write(out/"plan.json", plan())
    runs = []
    for seed in b.SEEDS:
        for method in METHODS:
            runs.append(fit(method, seed, tr, va, out))
    b.write(out/"selection.json", dict(plan=b.digest(out/"plan.json"),
                                      runs=runs, selected=select(runs)))


if __name__ == "__main__":
    args = arguments()
    train(args.out, args.archive, args.device)
