"""Recognize a digit by comparing ten class-specific function predictors."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import chunk_train as training
from chunk_train import arguments, b, cf

LAYOUTS = ("rows", "neighbors")
RULES = ("likelihood", "error")
SIGMA = .055  # Common scale chosen in the original validation experiment.


def windows(grid, layout):
    """Output three [image, prediction site, coefficient] tensors in reading order."""
    if layout == "rows":
        return tuple(v.reshape(len(grid), 8, 6) for v in cf.triples(grid))
    if layout != "neighbors" or grid.ndim != 4 or grid.shape[1:] != (4, 4, 6):
        raise ValueError("Expected a known layout and 4 x 4 grids of six coefficients")
    above = F.pad(grid[:, :-1], (0, 0, 0, 0, 1, 0))
    left = F.pad(grid[:, :, :-1], (0, 0, 1, 0))
    return tuple(v.flatten(1, 2) for v in (above, left, grid))


def by_digit(features, labels, digit):
    mask = labels == digit
    return tuple(x[mask].flatten(0, 1) for x in features)


def costs(features, tables, sigma=SIGMA):
    """Both costs are minimized. Keep the site dimension for explanations."""
    a, d, target = features
    predictions, logits = cf.apply_tables(a, d, tables)
    errors = cf.integral_error(predictions, target.unsqueeze(-2))
    nll = -cf.log_joint(logits, errors, sigma).logsumexp(-1)
    mean = (predictions * logits.softmax(-1).unsqueeze(-1)).sum(-2)
    return torch.stack((nll, cf.integral_error(mean, target)), -1)


@torch.no_grad()
def site_costs(features, model):
    """[image, digit network, site, scoring rule]. No labels enter this call."""
    tables = model["tables"].to(features[0].device)
    if tables.shape != (10, cf.NEURONS, 7, 13):
        raise ValueError("Expected ten five-neuron networks in digit order")
    return torch.stack([costs(features, w, model["sigma"]) for w in tables], dim=1)


@torch.no_grad()
def scores(images, model, device="cpu"):
    """Return one total cost per image, candidate digit and rule. Lower wins."""
    images = torch.as_tensor(images)
    batches = []
    for batch in images.split(1024):
        features = windows(cf.chunks(batch.to(device)), model["layout"])
        batches.append(site_costs(features, model).sum(2))
    return torch.cat(batches)


def predict(images, model, rule=None, device="cpu"):
    """Each image goes to the network that best predicts its observed functions."""
    rule = model["rule"] if rule is None else rule
    return scores(images, model, device)[..., RULES.index(rule)].argmin(1)


def hits(totals, labels):
    return dict(zip(RULES, (totals.argmin(1) == labels[:, None]).sum(0).tolist()))


def choose(runs):
    # Stable ties follow layout, seed and rule order.
    candidates = [dict(layout=r["layout"], seed=r["seed"], rule=rule, hits=r["hits"][rule])
                  for r in runs for rule in RULES]
    return max(candidates, key=lambda x: x["hits"])


def recipe():
    return dict(archive=b.CHECKSUM, split_seed=b.SPLIT_SEED, layouts=list(LAYOUTS),
                rules=list(RULES), seeds=list(b.SEEDS), sigma=SIGMA, epochs=training.EPOCHS,
                batch=training.BATCH, neurons=cf.NEURONS, per_digit=cf.NEURONS*7*13,
                code=[b.digest(Path(p)) for p in (__file__, training.__file__, cf.__file__)])


def training_data(archive, device):
    if b.digest(archive) != b.CHECKSUM:
        raise ValueError("Different MNIST archive")
    with np.load(archive, allow_pickle=False) as data:
        images = torch.as_tensor(data["x_train"], device=device)
        labels = torch.as_tensor(data["y_train"], dtype=torch.long, device=device)
    grids = cf.chunks(images)
    return [(grids[ids], labels[ids]) for ids in b.split()]


def fit(out, archive, device):
    b.configure(device)
    (train, y), (valid, vy) = training_data(archive, device)
    out.mkdir(parents=True, exist_ok=False)
    b.write(out/"plan.json", recipe())
    runs = []
    for layout in LAYOUTS:
        tr, va = windows(train, layout), windows(valid, layout)
        # Each network gets its own preprocessing statistics and training split.
        sets = []
        for digit in range(10):
            own = by_digit(tr, y, digit)
            mapping = training.input_map(own)
            sets.append((training.prepare(own, mapping),
                         training.prepare(by_digit(va, vy, digit), mapping), mapping))
        for seed in b.SEEDS:
            print("Fitting", layout, seed, flush=True)
            states, history = [], []
            for digit, samples in enumerate(sets):
                model, losses = training.train_one(*samples, seed, SIGMA)
                states.append(model["tables"])
                history.append(dict(digit=digit, train=len(samples[0]), validation=len(samples[1]),
                                    epoch=model["epoch"], nll=losses))
            model = dict(layout=layout, seed=seed, sigma=SIGMA, tables=torch.stack(states))
            detail = site_costs(va, model)
            for digit, row in enumerate(history):
                measured = float(detail[vy == digit, digit, :, 0].mean())
                if abs(measured - min(row["nll"])) > 1e-4:
                    raise ValueError("Exported network failed to reproduce its validation result")
            counts = hits(detail.sum(2), vy)
            model["rule"] = max(RULES, key=counts.get)
            file = out/f"{layout}-{seed}.pt"
            torch.save(model, file)
            runs.append(dict(layout=layout, seed=seed, history=history, hits=counts,
                             file=file.name, sha256=b.digest(file)))
            print("Validation", layout, seed, counts, flush=True)
    choice = choose(runs)
    b.write(out/"selection.json", dict(plan=b.digest(out/"plan.json"), runs=runs, selected=choice))
    print("Selected", choice)


if __name__ == "__main__":
    args = arguments(__doc__)
    fit(args.out, args.archive, args.device)
