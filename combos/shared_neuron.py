"""Grow a single scalar correction on the frozen 32-signal digit classifier."""
import argparse
from collections import defaultdict, Counter
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from backprop import DigitNet, SOURCE, prepare, snapshot
from growth import file_hash
from lab import ROOT, digest, reviewed, save_json
from mistake_eval import read
from mistake_growth import load_model
from stable import paired

PARENT = ROOT / "runs" / "backprop"
BASE = PARENT / "joint.pt"
DEFAULT = ROOT / "runs" / "shared-neuron"
SEEDS = (183, 184, 185)
CHECKS = (50, 100, 200, 400)
MIN_FAMILIES = 3


class OneNeuron(nn.Module):
    """One bounded value per image. All ten score changes are multiples of it."""
    def __init__(self, hidden_signals=32):
        super().__init__()
        self.sensor = nn.Linear(49 + hidden_signals, 1)
        self.links = nn.Parameter(torch.zeros(10))

    def signal(self, features):
        return 2 * self.sensor(features).sigmoid() - 1

    def forward(self, features):
        return self.signal(features) * self.links


def features(net, x, grid):
    hidden = net.responses(x, grid).sigmoid()
    return net.head(hidden), torch.cat((grid, hidden), dim=1)


class PatchedNet(nn.Module):
    def __init__(self, base, unit):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.unit = unit

    def forward(self, x, grid):
        z, f = features(self.base, x, grid)
        return z + self.unit(f)


def load_shared(path=DEFAULT / "neuron.pt"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = DigitNet(state["rules"], 4)
    net.load_state_dict(state["base"])
    unit = OneNeuron()
    unit.load_state_dict(state["unit"])
    return PatchedNet(net, unit).eval()


@torch.no_grad()
def predict(net, images):
    """Binary 25x25 images with any leading batch dimensions."""
    x, g = prepare(images, next(net.parameters()).device)
    result = [net(a, b).argmax(1) for a, b in
              zip(x.reshape(-1, 25, 25).split(256), g.reshape(-1, 49).split(256))]
    return torch.cat(result).view(images.shape[:-2])


def collect(rows, heights, used):
    """Discard exact overlaps. Repeated sizes of one glyph never add extra families."""
    views, skipped = [], Counter()
    for r in rows:
        for h, bits in zip(heights, r["masks"], strict=True):
            if len(bits) != 625 or "1" not in bits or set(bits) - set("01"):
                raise ValueError("Invalid input raster")
            if bits in used:
                skipped[h] += 1
                continue
            used.add(bits)
            views.append((r["family"], h, r["digit"], bits))
    return views, dict(skipped)


def original_masks(data, split):
    x, _ = paired(data, split)
    return {row.tobytes().decode("ascii") for row in
            (x.reshape(-1, 625).numpy().astype(np.uint8) + ord("0"))}


def tensors(rows):
    x = np.frombuffer("".join(r[3] for r in rows).encode("ascii"), np.uint8)
    return torch.from_numpy(x.reshape(-1, 25, 25) - ord("0")).float(), torch.tensor([r[2] for r in rows])


@torch.no_grad()
def cache(net, rows):
    x, labels = tensors(rows)
    x, grid = prepare(x, "cpu")
    scores, signals = zip(*(features(net, a, b) for a, b in zip(x.split(256), grid.split(256))))
    return torch.cat(scores), torch.cat(signals), labels


def recurrence(rows, start, end):
    """Retain the direction of the error and require the very same view to fail twice."""
    common = defaultdict(set)
    support = defaultdict(set)
    for (family, _, digit, _), p, q in zip(rows, start, end, strict=True):
        if q != digit:
            support[digit, q].add(family)
            if p == q:
                common[digit, q].add(family)
    order = sorted(support, key=lambda k: (-len(common[k]), -len(support[k]), k))
    return [dict(pair=k, families=len(support[k]), persistent=len(common[k]),
                 eligible=len(common[k]) >= MIN_FAMILIES) for k in order]


def metrics(z, y, pred):
    before = z.argmax(1) == y
    after = pred == y
    return dict(n=len(y), before=int(before.sum()), after=int(after.sum()),
                fixed=int((~before & after).sum()), broken=int((before & ~after).sum()))


def trial(kind, seed, train, validation, focus, pair):
    torch.manual_seed(seed)
    z, f, y = train
    vz, vf, vy = validation
    mask = torch.ones(10)
    if kind == "pair":
        mask.zero_()
        mask[list(pair)] = 1
    if kind == "offset":
        unit = nn.Parameter(torch.zeros(10))
        params = [unit]
        def delta(inputs):
            return unit.expand(len(inputs), -1)
    else:
        unit = OneNeuron()
        params = list(unit.parameters())
        def delta(inputs):
            return unit(inputs) * mask

    opt = torch.optim.Adam(params, lr=0.04)
    history, best = [], None
    for step in range(1, max(CHECKS) + 1):
        loss = (F.cross_entropy(z + delta(f), y, reduction="none") * focus).mean()
        loss = loss + 0.00005 * sum(p.square().sum() for p in params)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step not in CHECKS:
            continue
        with torch.no_grad():
            candidate = vz + delta(vf)
            stats = metrics(vz, vy, candidate.argmax(1))
            ce = F.cross_entropy(candidate, vy).item()
            history.append(dict(step=step, loss=ce, **stats))
            rank = stats["after"], -stats["broken"], -ce
            if best is None or rank > best[0]:
                if kind == "offset":
                    weights = unit.detach().clone()
                else:
                    weights = snapshot(unit)
                    weights["links"] *= mask
                best = rank, step, weights
    return best, dict(seed=seed, history=history)


def select(out):
    from backprop import load_net

    if (out / "selection.json").exists() or (out / "neuron.pt").exists():
        raise FileExistsError("Use a new run directory")
    torch.set_num_threads(2)
    start_time = monotonic()
    prior = read(PARENT / "selection.json")
    data = reviewed(SOURCE / "review.json")
    if (file_hash(BASE) != prior["hashes"]["joint"] or digest(data) != prior["review"]
            or file_hash(SOURCE / "mistakes.pt") != prior["source"]):
        raise ValueError("Changed source network or development data")
    net = load_net(BASE).requires_grad_(False)
    initial = DigitNet.from_grown(load_model(SOURCE / "mistakes.pt")).float().eval()
    doc = read(out / "development.json")
    if {r["family"] for r in doc["train"]} & {r["family"] for r in doc["validation"]}:
        raise ValueError("Overlapping families")
    used = set()
    rows, tr_skip = collect(doc["train"], doc["heights"], used)
    used.update(original_masks(data, "train"))
    val, va_skip = collect(doc["validation"], doc["heights"], used)
    train = cache(net, rows)
    validation = cache(net, val)
    before = cache(initial, rows)[0].argmax(1).tolist()
    pred = train[0].argmax(1).tolist()
    patterns = recurrence(rows, before, pred)
    eligible = {tuple(p["pair"]) for p in patterns if p["eligible"]}
    if len(eligible) < 2:
        raise ValueError("Too few recurring confusions")
    top = patterns[0]["pair"]
    focus = torch.tensor([2. if (r[2], q) in eligible and p == q else 1.
                          for r, p, q in zip(rows, before, pred)])
    print(len(eligible), "recurring directions,", int((focus > 1).sum()), "persistent views")
    selection = dict(parent=file_hash(BASE), source=prior["source"], epoch=prior["branches"]["joint"]["chosen"],
                     development=file_hash(out / "development.json"), skipped=dict(train=tr_skip, validation=va_skip),
                     torch=str(torch.__version__), patterns=patterns, strongest=top, trials={})
    controls = {}
    t = monotonic()
    for kind in ("shared", "pair", "offset"):
        trials = []
        best = None
        for seed in SEEDS if kind != "offset" else (SEEDS[0],):
            (rank, step, weights), record = trial(kind, seed, train, validation, focus, top)
            trials.append(record)
            if best is None or rank > best[0]:
                best = rank, seed, step, weights
        rank, seed, step, weights = best
        selection["trials"][kind] = dict(seed=seed, step=step, trials=trials)
        print(kind, "seed", seed, "step", step, "validation correct", rank[0], "broken", -rank[1])
        if kind == "shared":
            with (out / "neuron.pt").open("xb") as fp:
                torch.save(dict(rules=net.rules, base=snapshot(net), unit=weights), fp)
            chosen = load_shared(out / "neuron.pt")
            controls["mean"] = chosen.unit.signal(train[1]).detach().mean()
            selection["fit_seconds"] = round(monotonic()-t, 3)
        else:
            controls[kind] = weights
    with (out / "controls.pt").open("xb") as fp:
        torch.save(controls, fp)
    if file_hash(BASE) != selection["parent"]:
        raise ValueError("Base model changed")
    selection["hashes"] = {name: file_hash(out/name) for name in ("neuron.pt", "controls.pt")}
    selection["total_seconds"] = round(monotonic()-start_time, 3)
    save_json(out / "selection.json", selection)
    print("Selected and locked", out, "in", selection["total_seconds"], "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    select(parser.parse_args().out)
