"""MNIST comparisons for Digit Lab, Bigger Grid and the spatial digit classifiers."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# The original app and Bigger Grid both have a network.py. Keep the app
# under a separate name so the spatial code can use its normal imports.
spec = importlib.util.spec_from_file_location("digit_lab", ROOT / "network.py")
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)
sys.path.insert(0, str(ROOT / "sigmoid"))
from model import Curves, DigitNet, THRESHOLD, ink_grid
from network import ShapeNet, overlap
from shared_neuron import OneNeuron, PatchedNet, features

ARCHIVE = Path.home() / "OneDrive/Dokument/ChatGPT/neuralnetwork/output/digit-images/mnist.npz"
CHECKSUM = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
GEOMETRY = ROOT / "combos/runs/cycle-two/render_cycle-184.pt"
TARGETS = ROOT / "biggergrid/data/targets.json"
SEEDS = (183, 184, 185)
SPLIT_SEED = 2026
EPOCHS, BATCH = 20, 500
PENALTY = .001
WIDTHS = {"spatial32": 4, "spatial33": 5, "spatial35": 7, "binary35": 7,
          "hidden": 7, "fixed_out": 7, "joint": 7}
DESIGNS = {
    "spatial35": "Spatial 35", "hidden": "Learned hidden curves",
    "joint": "Learned hidden + output", "fixed_out": "Learned hidden + fixed output",
    "binary35": "Spatial 35 binary", "spatial32": "Spatial 32",
    "patch": "Spatial 32 + one neuron", "spatial33": "Spatial 33",
    "lab_binary": "Digit Lab binary", "lab_gray": "Digit Lab grayscale",
    "full8": "Full-size Digit Lab", "shape7": "Bigger Grid 7",
    "shape32": "Bigger Grid 32", "cnn": "Small CNN",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def configure(device):
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda":
        torch.cuda.init()


def split():
    order = np.random.default_rng(SPLIT_SEED).permutation(60000)
    return order[:50000], order[50000:]


def inputs(images, labels, device):
    """All transforms operate on one image at a time. No fitted normalization."""
    x = torch.from_numpy(images).float() / 255
    y = torch.from_numpy(labels).long()
    tiny = F.adaptive_avg_pool2d(x[:, None], (7, 5)).flatten(1)
    gray = F.interpolate(x[:, None], (25, 25), mode="bilinear",
                         align_corners=False, antialias=True)[:, 0]
    binary = (gray >= THRESHOLD).float()
    values = dict(y=y, full=x.flatten(1), tiny=tiny, bits=(tiny >= THRESHOLD).float(),
                  gray=gray, binary=binary, grid=ink_grid(gray), bgrid=ink_grid(binary))
    return {k: v.to(device) for k, v in values.items()}


def development(path, device):
    if digest(path) != CHECKSUM:
        raise ValueError("Expected the original Keras MNIST archive")
    with np.load(path, allow_pickle=False) as data:
        x, y = data["x_train"], data["y_train"]
    assert x.shape == (60000, 28, 28) and y.shape == (60000,)
    return tuple(inputs(x[ids], y[ids], device) for ids in split())


class Spatial(nn.Module):
    """Use the project's spatial feature extractor, with optional per-unit curves."""
    def __init__(self, kind, rules):
        super().__init__()
        self.base = DigitNet(rules, WIDTHS[kind], grayscale=kind != "binary35")
        self.hidden = Curves(35) if kind in ("hidden", "joint", "fixed_out") else nn.Sigmoid()
        self.output = Curves(10) if kind == "joint" else nn.Sigmoid() if kind == "fixed_out" else None

    def forward(self, image, grid):
        response = self.base.responses(image, grid)
        scores = self.base.head(self.hidden(response))
        return scores if self.output is None else 10 * self.output(scores)


def build(kind, rules):
    if kind in WIDTHS:
        return Spatial(kind, rules)
    if kind == "patch":
        return PatchedNet(DigitNet(rules, 4, grayscale=True), OneNeuron())
    if kind.startswith("lab_"):
        return lab.DigitNetwork()
    if kind == "full8":
        net = lab.DigitNetwork()
        net.hidden = nn.Linear(784, 8)
        nn.init.xavier_uniform_(net.hidden.weight)
        nn.init.zeros_(net.hidden.bias)
        return net
    if kind.startswith("shape"):
        return ShapeNet(int(kind[5:]))
    if kind == "cnn":
        return nn.Sequential(nn.Conv2d(1, 6, 5), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(6, 8, 3), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(128, 10))
    raise ValueError(kind)


def forward(net, kind, d, ids):
    if kind in ("lab_gray", "lab_binary", "full8"):
        key = {"lab_gray": "tiny", "lab_binary": "bits", "full8": "full"}[kind]
        return net(d[key][ids])[0]
    if kind.startswith("shape"):
        return net(d["gray"][ids])
    if kind == "cnn":
        return net(d["gray"][ids, None])
    if kind == "binary35":
        return net(d["binary"][ids], d["bgrid"][ids])
    if kind == "patch" and "cached" in d:
        return d["cached"][ids] + net.unit(d["signals"][ids])
    return net(d["gray"][ids], d["grid"][ids])


@torch.no_grad()
def cache(base, data):
    chunks = [features(base, a, b) for a, b in zip(data["gray"].split(BATCH),
                                                   data["grid"].split(BATCH), strict=True)]
    return dict(y=data["y"], cached=torch.cat([c[0] for c in chunks]),
                signals=torch.cat([c[1] for c in chunks]))


def loss(kind, z, y, ref):
    if kind.startswith("shape"):
        return F.binary_cross_entropy_with_logits(z, ref[y])
    return F.cross_entropy(z, y)


def predict(kind, z, ref):
    if kind.startswith("shape"):
        return overlap(z >= 0, ref).argmax(1)
    return z.argmax(1)


@torch.no_grad()
def evaluate(net, kind, data, ref):
    net.eval()
    y = data["y"]
    parts = [forward(net, kind, data, slice(i, i + BATCH)) for i in range(0, len(y), BATCH)]
    scores = torch.cat(parts)
    p = predict(kind, scores, ref)
    value = float(loss(kind, scores, y, ref))
    if not math.isfinite(value):
        raise ArithmeticError("Non-finite objective")
    return dict(correct=int((p == y).sum()), loss=value), p


def rates(net, kind):
    if kind in WIDTHS:
        groups = [(net.base.filters, .005), (net.base.grown, .01), (net.base.head, .015)]
        for layer in (net.hidden, net.output):
            if isinstance(layer, Curves):
                groups.append((layer, .005))
        return groups
    return [(net, dict(lab_gray=.03, lab_binary=.03, full8=.01, patch=.02,
                       shape7=.01, shape32=.01, cnn=.005)[kind])]


def restore(path, device):
    state = torch.load(path, weights_only=True, map_location="cpu")
    net = build(state["kind"], state["rules"])
    net.load_state_dict(state["weights"])
    return net.to(device).eval(), state


def fit(kind, seed, train, valid, ref, rules, out, device):
    torch.manual_seed(seed)
    net = build(kind, rules).to(device)
    if kind == "patch":
        # Only the single new neuron is fitted, on the frozen selected parent.
        parent, _ = restore(out / f"spatial32-{seed}.pt", device)
        net.base.load_state_dict(parent.base.state_dict())
    groups = rates(net, kind)
    optimizer = torch.optim.Adam([dict(params=[p for p in module.parameters() if p.requires_grad],
                                       lr=lr) for module, lr in groups])
    curves = [p for m, _ in groups if isinstance(m, Curves) for p in m.parameters()]
    generator = torch.Generator().manual_seed(seed)
    history, best = [], None
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    if kind == "patch":
        train, valid = cache(net.base, train), cache(net.base, valid)
    for epoch in range(1, EPOCHS + 1):
        net.train()
        factor = 1. if epoch <= 14 else .3 if epoch <= 18 else .1
        for group, (_, lr) in zip(optimizer.param_groups, groups, strict=True):
            group["lr"] = lr * factor
        permutation = torch.randperm(len(train["y"]), generator=generator).to(device)
        for ids in permutation.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            scores = forward(net, kind, train, ids)
            objective = loss(kind, scores, train["y"][ids], ref)
            if curves:
                objective = objective + PENALTY * torch.cat(curves).square().mean()
            objective.backward()
            optimizer.step()
        metrics, _ = evaluate(net, kind, valid, ref)
        history.append(metrics)
        rank = (metrics["correct"], -metrics["loss"])
        if best is None or rank > best[0]:
            weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best = rank, epoch, weights
        if epoch % 5 == 0:
            print(kind, seed, epoch, metrics["correct"], round(perf_counter()-start, 1), flush=True)
    seconds = perf_counter()-start
    _, epoch, weights = best
    net.load_state_dict(weights)
    training, _ = evaluate(net, kind, train, ref)
    file = out / f"{kind}-{seed}.pt"
    with file.open("xb") as f:
        torch.save(dict(kind=kind, seed=seed, epoch=epoch, weights=weights, rules=rules,
                        targets=ref.cpu()), f)
    record = dict(kind=kind, seed=seed, epoch=epoch, seconds=round(seconds, 3),
                  params=sum(p.numel() for p in net.parameters()),
                  trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                  train=training, validation=history[epoch-1], history=history,
                  rates=[lr for _, lr in groups], file=file.name, sha256=digest(file))
    print("Selected", kind, seed, epoch, best[0][0], record["seconds"], flush=True)
    return record


def train(out, path, device):
    configure(device)
    started = perf_counter()
    out.mkdir(exist_ok=False, parents=True)
    rules = torch.load(GEOMETRY, weights_only=True, map_location="cpu")["rules"]
    targets = read(TARGETS)[0]["digits"]
    ref = torch.tensor([[int(v) for v in row] for row in targets],
                       dtype=torch.float32, device=device).reshape(10, 25, 25)
    meta = dict(archive=CHECKSUM, split_seed=SPLIT_SEED, seeds=SEEDS, epochs=EPOCHS,
                batch=BATCH, designs=DESIGNS, rules=rules, targets=digest(TARGETS),
                torch=str(torch.__version__), numpy=np.__version__, device=device,
                hardware=torch.cuda.get_device_name() if device=="cuda" else "CPU",
                code=digest(Path(__file__)))
    write(out / "plan.json", meta)
    np.savez(out / "indices.npz", train=split()[0], validation=split()[1])
    tr, va = development(path, device)
    print("Development ready", meta["hardware"], round(perf_counter()-started, 1), flush=True)
    runs = []
    for kind in DESIGNS:
        for seed in SEEDS:
            row = fit(kind, seed, tr, va, ref, rules, out, device)
            write(out / f"{kind}-{seed}.json", row)
            runs.append(row)
    write(out / "selection.json", dict(plan=meta, runs=runs, seconds=perf_counter()-started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    train(args.out, args.archive, args.device)
