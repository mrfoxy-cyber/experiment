"""Fit one shared correction neuron on each frozen regional MNIST model."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import benchmark as b
import mixed
import regional as reg
from regional_score import lock
import shared_neuron as shared

KIND = "regional_neuron"
EXTRA = 49 + reg.SIGNALS + 1 + 10
RATE, PENALTY = .04, .00005
MIN_SOURCES = 3


class Corrected(reg.Regional):
    """Reuse the trained input and output curves exactly, then adjust final scores."""
    def __init__(self, parent):
        nn.Module.__init__(self)
        self.base, self.hidden, self.output = parent.base, parent.hidden, parent.output
        self.requires_grad_(False)
        self.unit = shared.OneNeuron(reg.SIGNALS)

    def features(self, x, grid):
        hidden = self.hidden(self.base.responses(x, grid))
        scores = 10 * self.output(self.base.head(hidden))
        return scores, torch.cat((grid, hidden), dim=1)

    def forward(self, x, grid):
        scores, inputs = self.features(x, grid)
        return scores + self.unit(inputs)


def restore(file, device="cpu"):
    state = torch.load(file, map_location="cpu", weights_only=True)
    if state["kind"] != KIND:
        raise ValueError("Expected a regional model with one shared neuron")
    net = Corrected(reg.Regional(state["rules"]))
    net.load_state_dict(state["weights"])
    return net.to(device).eval(), state


@torch.no_grad()
def cache(net, pair):
    scores, inputs = [], []
    for view in pair:
        chunks = [net.features(a, g) for a, g in zip(view["gray"].split(b.BATCH),
                                                    view["grid"].split(b.BATCH), strict=True)]
        z, f = zip(*chunks)
        scores.append(torch.cat(z))
        inputs.append(torch.cat(f))
    return torch.stack(scores), torch.stack(inputs), pair[0]["y"]


def recurring_weights(y, previous, current):
    """Each training source counts once per directed confusion, even across two sizes."""
    persistent = (previous == current) & (current != y)
    direction = y * 10 + current
    duplicate = persistent.all(0) & (direction[0] == direction[1])
    unique = persistent.clone()
    unique[1, duplicate] = False
    support = torch.bincount(direction[unique], minlength=100)
    focus = persistent & (support[direction] >= MIN_SOURCES)
    return 1. + focus.float(), support.reshape(10, 10)


def metrics(scores, y):
    p = scores.argmax(-1)
    result = mixed.counts(y, *p)
    result["mean_loss"] = float(F.cross_entropy(scores.flatten(0, 1), y.repeat(2)))
    return result


def fit_unit(train, valid, weights):
    z, f, y = train
    vz, vf, vy = valid
    labels = y.repeat(2)
    history, best = [], None
    for init in shared.SEEDS:
        torch.manual_seed(init)
        unit = shared.OneNeuron(reg.SIGNALS).to(f.device)
        opt = torch.optim.Adam(unit.parameters(), lr=RATE)
        for step in range(1, max(shared.CHECKS) + 1):
            opt.zero_grad(set_to_none=True)
            logits = z + unit(f)
            losses = F.cross_entropy(logits.flatten(0, 1), labels, reduction="none")
            loss = (losses * weights.flatten()).mean() + PENALTY * sum(
                param.square().sum() for param in unit.parameters())
            loss.backward()
            opt.step()
            if step in shared.CHECKS:
                with torch.no_grad():
                    v = metrics(vz + unit(vf), vy)
                record = dict(init=init, step=step, validation=v)
                history.append(record)
                if best is None or mixed.rank(v) > mixed.rank(best[0]["validation"]):
                    best = record, {k: t.detach().cpu().clone() for k, t in unit.state_dict().items()}
    return best[0], best[1], history


def train_one(folder, out, rows, train, valid, device):
    start = perf_counter()
    global_row, row = rows
    seed = row["seed"]
    parent, state = reg.restore(folder / "regional" / row["file"], device)
    net = Corrected(parent).to(device).eval()
    baseline, _ = b.restore(folder / "mixed" / global_row["file"], device)
    previous = torch.stack([b.evaluate(baseline, "joint", d, None)[1] for d in train])
    data = cache(net, train)
    z, _, y = data
    focus, support = recurring_weights(y, previous, z.argmax(-1))
    validation = cache(net, valid)
    check = metrics(validation[0], validation[2])
    if any(check[k] != row["validation"][k] for k in ("both", "correct28", "correct56")):
        raise ValueError("Regional validation predictions did not replay")
    print("Parent", seed, "both correct", check["both"], "weighted training views",
          int((focus > 1).sum()), flush=True)
    choice, weights, history = fit_unit(data, validation, focus)
    net.unit.load_state_dict(weights)
    if sum(p.numel() for p in net.parameters() if p.requires_grad) != EXTRA:
        raise ValueError("Unexpected trainable parameters")
    for name, value in state["weights"].items():
        if not torch.equal(value, net.state_dict()[name].cpu()):
            raise ValueError("Parent weights changed")
    file = out / f"neuron-{seed}.pt"
    with file.open("xb") as f:
        torch.save(dict(kind=KIND, seed=seed, epoch=state["epoch"], parent=row["sha256"],
                        rules=state["rules"], input_sizes=state["input_sizes"], pooling=state["pooling"],
                        init=choice["init"], step=choice["step"],
                        weights={k: v.cpu() for k, v in net.state_dict().items()}), f)
    result = dict(seed=seed, parent=row["sha256"], global_source=global_row["sha256"],
                  file=file.name, sha256=b.digest(file), parent_validation=check, **choice,
                  history=history, recurring_sources=support.tolist(),
                  weighted_views=int((focus > 1).sum()), seconds=round(perf_counter()-start, 3))
    b.write(file.with_suffix(".json"), result)
    print("Selected", seed, choice, flush=True)
    return result


def plan(folder):
    return dict(code=b.digest(Path(__file__)), neuron_code=b.digest(Path(shared.__file__)),
                baseline=b.digest(folder / "regional/selection.json"), archive=b.CHECKSUM,
                split_seed=b.SPLIT_SEED, seeds=list(b.SEEDS), initializations=list(shared.SEEDS),
                steps=list(shared.CHECKS), rate=RATE, penalty=PENALTY, min_sources=MIN_SOURCES,
                extra=EXTRA, total=reg.PARAMS + EXTRA, sizes=[28, 56],
                selection="total correct views, both correct, then lowest mean validation loss")


def train(folder, path, device, destination):
    b.configure(device)
    if b.digest(path) != b.CHECKSUM:
        raise ValueError("Expected original MNIST archive")
    fits, _ = lock(folder, folder / "regional")
    out = folder / destination
    out.mkdir(exist_ok=False)
    settings = plan(folder)
    b.write(out / "plan.json", settings)
    with np.load(path, allow_pickle=False) as archive:
        x, y = archive["x_train"], archive["y_train"]
    train_set, validation = [mixed.paired_inputs(x[i], y[i], device) for i in b.split()]
    runs = [train_one(folder, out, rows, train_set, validation, device)
            for rows in zip(fits["global"], fits["regional"], strict=True)]
    choice = max(runs, key=lambda r: mixed.rank(r["validation"]))["file"]
    b.write(out / "selection.json", dict(plan=settings, device=device, torch=str(torch.__version__),
                                        runs=runs, chosen_by_validation=choice))
    print("Selected by validation", choice)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path, default=b.ARCHIVE)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out", default="regional-neuron")
    args = parser.parse_args()
    train(args.folder, args.archive, args.device, args.out)
