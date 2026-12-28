"""Fit independent directional predictors, using only training and validation images."""
import math
from pathlib import Path

import torch

import chunk_directions as dirs
from chunk_digits import b, cf, training, SIGMA

SOURCE = Path("run/chunk-digits")
CONTROL_SEED = 186
NEW = dirs.DIRECTIONS[1:]


def recipe():
    return dict(seeds=list(b.SEEDS), control_seed=CONTROL_SEED, directions=list(dirs.DIRECTIONS),
                code=[b.digest(Path(p)) for p in (__file__, dirs.__file__, cf.__file__, training.__file__)],
                source=b.digest(SOURCE/"selection.json"), archive=b.CHECKSUM, split_seed=b.SPLIT_SEED,
                epochs=training.EPOCHS, batch=training.BATCH, sigma=SIGMA, pools=list(dirs.POOLS))


def previous(seed):
    record = b.read(SOURCE/"selection.json")
    row = next(r for r in record["runs"] if r["layout"] == "neighbors" and r["seed"] == seed)
    file = SOURCE/row["file"]
    if b.digest(file) != row["sha256"]:
        raise ValueError("Original model changed")
    old = torch.load(file, map_location="cpu", weights_only=True)
    if old["sigma"] != SIGMA or old["layout"] != "neighbors" or old["seed"] != seed:
        raise ValueError("Original model is incompatible")
    return old["tables"]


def parallel_losses(tables, samples):
    """Independent training.loss calls, batched over directions, no shared weights."""
    x = samples[:, :, :12]
    w = tables.flatten(1, 2)
    raw = torch.bmm(x, w[:, :, :12].transpose(1, 2)) + w[:, None, :, 12]
    out = raw.unflatten(-1, (cf.NEURONS, 7))
    error = (out[..., :6]-samples[:, :, None, 12:]).square().sum(-1)
    return -cf.log_joint(out[..., 6], error, SIGMA).logsumexp(-1).mean(-1)


def fit_directions(train, valid, mappings, seed):
    torch.manual_seed(seed)
    template = cf.Predictors()
    tables = template.tables.detach().to(train.device).repeat(len(train), 1, 1, 1).requires_grad_()
    opt = torch.optim.Adam([tables], lr=.006)
    gen = torch.Generator(device=train.device).manual_seed(seed)
    histories = [[] for _ in mappings]
    best = [None]*len(mappings)
    for epoch in range(training.EPOCHS):
        t = epoch / (training.EPOCHS-1)
        opt.param_groups[0]["lr"] = .0003 + .0057*(.5 + .5*math.cos(math.pi*t))
        order = torch.randperm(train.size(1), generator=gen, device=train.device)
        for ids in order.split(training.BATCH):
            opt.zero_grad(set_to_none=True)
            # Summation gives each disjoint table the gradient of its own mean loss.
            parallel_losses(tables, train.index_select(1, ids)).sum().backward()
            opt.step()
        with torch.no_grad():
            for i, nll in enumerate(parallel_losses(tables, valid).tolist()):
                if not math.isfinite(nll):
                    raise ValueError("Nonfinite validation likelihood")
                if not histories[i] or nll < min(histories[i]):
                    best[i] = tables[i].detach().clone()
                histories[i].append(nll)
    exported = []
    with torch.no_grad():
        for fitted, mapping in zip(best, mappings, strict=True):
            template.tables.copy_(fitted)
            exported.append(template.export(mapping))
    return torch.stack(exported), histories


def prepare(grid, valid, directions):
    train_sets, valid_sets, maps = [], [], []
    for direction in directions:
        tr = tuple(x.flatten(0, 1) for x in dirs.windows(grid, direction))
        va = tuple(x.flatten(0, 1) for x in dirs.windows(valid, direction))
        mapping = training.input_map(tr)
        train_sets.append(training.prepare(tr, mapping))
        valid_sets.append(training.prepare(va, mapping))
        maps.append(mapping)
    return torch.stack(train_sets), torch.stack(valid_sets), maps


def evaluate(logs, labels):
    def hits(site_scores):
        return int((site_scores.sum(-1).argmax(1) == labels).sum())
    scores = {d:hits(x) for d,x in zip(dirs.DIRECTIONS, logs, strict=True)}
    for group, block in zip(("corners","axes"), logs.split(4), strict=True):
        for pool in dirs.POOLS:
            scores[f"{group}_{pool}"] = hits(dirs.combine(block, pool))
    return scores


def validate(valid, labels, tables, history):
    logs = torch.stack([dirs.log_density(valid, d, w) for d,w in zip(dirs.DIRECTIONS, tables, strict=True)])
    for digit in range(10):
        for i,direction in enumerate(NEW):
            measured = -float(logs[i+1, labels == digit, digit].mean())
            losses = history[digit][direction]
            if len(losses) != training.EPOCHS or abs(measured-min(losses)) > 1e-4:
                raise ValueError("Exported predictor failed to reproduce validation likelihood")
    return evaluate(logs, labels)


def select(runs):
    # Choose the aggregation within each interpretation on validation, keeping
    # a single matched seed for the primary comparison with the old model.
    baseline = b.read(SOURCE/"selection.json")["selected"]
    if baseline["layout"] != "neighbors" or baseline["rule"] != "likelihood":
        raise ValueError("Expected the two-neighbor baseline")
    row = next(r for r in runs if r["seed"] == baseline["seed"])
    best = {g:max(dirs.POOLS, key=lambda p: row["validation"][f"{g}_{p}"]) for g in dirs.GROUPS}
    group = max(best, key=lambda g: row["validation"][f"{g}_{best[g]}"])
    return dict(seed=row["seed"], pools=best, group=group, pool=best[group])


def fit(out, archive, device):
    b.configure(device)
    (train,y), (valid,vy) = dirs.cd.training_data(archive, device)
    out.mkdir(parents=True, exist_ok=False)
    b.write(out/"plan.json", recipe())
    states = {seed: [] for seed in b.SEEDS}
    records = {seed: [] for seed in b.SEEDS}
    extra, extra_history = [], []
    for digit in range(10):
        print("Digit", digit, flush=True)
        a, v = train[y == digit], valid[vy == digit]
        data = prepare(a, v, NEW)
        for seed in b.SEEDS:
            weights, history = fit_directions(*data, seed)
            states[seed].append(weights)
            records[seed].append(dict(zip(NEW, history, strict=True)))
            print("  seed", seed, "done", flush=True)
        # One more copy of the old direction for a four-model control.
        tr, va, mappings = prepare(a, v, dirs.CORNERS[:1])
        control, hist = training.train_one(tr[0], va[0], mappings[0], CONTROL_SEED, SIGMA)
        extra.append(control["tables"])
        extra_history.append(hist)
    control_file = out/"control.pt"
    torch.save(torch.stack(extra), control_file)
    runs = []
    for seed in b.SEEDS:
        tables = torch.cat((previous(seed)[None], torch.stack(states[seed], dim=1)))
        valid_hits = validate(valid, vy, tables, records[seed])
        file = out/f"directions-{seed}.pt"
        torch.save(tables, file)
        runs.append(dict(seed=seed, validation=valid_hits, file=file.name,
                         sha256=b.digest(file), history=records[seed]))
        print("Validation", seed, valid_hits, flush=True)
    selected = select(runs)
    b.write(out/"selection.json", dict(plan=b.digest(out/"plan.json"), runs=runs, selected=selected,
                                       control=b.digest(control_file), control_history=extra_history))
    print("Selected", selected)


if __name__ == "__main__":
    args = training.arguments(__doc__)
    fit(args.out, args.archive, args.device)
