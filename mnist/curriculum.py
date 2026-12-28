"""Teach a fresh regional model strokes, shapes and finally both MNIST sizes."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import benchmark as b
import drawing_lessons as drawings
import mixed
import regional as reg
from regional_score import lock as regional_lock

WARMUP = len(drawings.LESSONS)
# The 20-update-block control decays at blocks 15 and 19. Share the prefix
# until the two schedules start using different rates.
BRANCH = 14 - WARMUP
SCHEDULES = {"matched": b.EPOCHS - WARMUP, "extended": b.EPOCHS}


def plan(folder):
    return dict(code=b.digest(Path(__file__)), drawings=b.digest(Path(drawings.__file__)),
                baseline=b.digest(folder / "regional/selection.json"),
                archive=b.CHECKSUM, split_seed=b.SPLIT_SEED, seeds=list(b.SEEDS),
                lessons={k:list(v) for k,v in drawings.LESSONS.items()}, drawing_seeds=drawings.SEEDS,
                lesson_pairs=drawings.FIT, check_pairs=drawings.CHECK, digit_epochs=SCHEDULES,
                pretraining_epochs=WARMUP, shared_prefix=BRANCH, batch_pairs=b.BATCH,
                params=reg.PARAMS, sizes=[28,56], primary="matched",
                selection="total correct readings, both correct, then lowest mean validation loss")


def initialize(seed, rules, previous=None):
    """Keep the original initialization of the task-specific head and output curves."""
    torch.manual_seed(seed)
    net = reg.Regional(rules)
    if previous is not None:
        source, state = reg.restore(previous)
        if state["seed"] != seed or state["rules"] != rules:
            raise ValueError("Wrong source for transfer")
        net.base.filters.load_state_dict(source.base.filters.state_dict())
        net.base.grown.load_state_dict(source.base.grown.state_dict())
        net.hidden.load_state_dict(source.hidden.state_dict())
    return net


def optimizer(net):
    groups = b.rates(net, "joint")
    opt = torch.optim.Adam([dict(params=m.parameters(), lr=rate, start_rate=rate)
                            for m, rate in groups])
    if sum(p.numel() for g in opt.param_groups for p in g["params"]) != reg.PARAMS:
        raise ValueError("Unexpected parameter count")
    return opt


def train_epoch(net, opt, pair, rng, clock):
    net.train()
    factor = 1. if clock <= 14 else .3 if clock <= 18 else .1
    for group in opt.param_groups:
        group["lr"] = group["start_rate"] * factor
    y = pair[0]["y"]
    order = torch.randperm(len(y), generator=rng).to(y.device)
    for ids in order.split(b.BATCH):
        opt.zero_grad(set_to_none=True)
        loss = mixed.objective(net, pair, ids)
        loss.backward()
        opt.step()


def snapshot(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}


def save(out, stage, seed, epoch, net, weights, parent):
    file = out / f"{stage}-{seed}.pt"
    with file.open("xb") as f:
        torch.save(dict(kind=reg.KIND, stage=stage, seed=seed, epoch=epoch, parent=parent,
                        rules=net.base.rules, weights=weights, input_sizes=[28,56], pooling=[2,2]), f)
    return dict(file=file.name, sha256=b.digest(file), parent=parent, stage=stage,
                seed=seed, epoch=epoch)


def teach(out, stage, rules, sources, device):
    print("Drawing", stage, flush=True)
    train, valid = [mixed.paired_inputs(*drawings.generate(stage, split, device), device)
                    for split in ("train", "validation")]
    rows = []
    for i, seed in enumerate(b.SEEDS):
        prior = sources[i] if sources else None
        net = initialize(seed, rules, out / prior["file"] if prior else None).to(device)
        before, _ = mixed.measure(net, valid, None)
        opt = optimizer(net)
        rng = torch.Generator().manual_seed(drawings.SEEDS[stage] + seed)
        train_epoch(net, opt, train, rng, 1)
        after, pred = mixed.measure(net, valid, None)
        row = save(out, stage, seed, 1, net, snapshot(net), prior["sha256"] if prior else None)
        row.update(before=before, validation=after)
        rows.append(row)
        print(stage, seed, "both before/after", before["both"], after["both"],
              "28 and 56", after["correct28"], after["correct56"], flush=True)
        if i == 0:
            samples = dict(images=(valid[0]["gray"][:100].cpu().numpy()*255).round().astype("uint8"),
                           labels=valid[0]["y"][:100].cpu().numpy())
        samples[f"seed{seed}"] = np.asarray(pred)[:, :100]
    with (out / f"{stage}.npz").open("xb") as f:
        np.savez_compressed(f, **samples)
    b.write(out / f"{stage}.json", rows)
    return rows


def train_digits(out, rules, source, train, valid, device):
    seed = source["seed"]
    net = initialize(seed, rules, out / source["file"]).to(device)
    opt = optimizer(net)
    rng = torch.Generator().manual_seed(seed)
    start = perf_counter()
    history = []
    best = None

    def record(epoch, phase):
        nonlocal best
        stat, _ = mixed.measure(net, valid, None)
        history.append(stat)
        if best is None or mixed.rank(stat) > best[0]:
            best = mixed.rank(stat), epoch, snapshot(net)
        print(phase, seed, epoch, stat["correct28"], stat["correct56"], stat["both"],
              round(perf_counter()-start,1), flush=True)

    record(0, "digits")
    for epoch in range(1, BRANCH+1):
        train_epoch(net, opt, train, rng, epoch)
        record(epoch, "digits")
    prefix = history.copy(), best
    branch = snapshot(net), deepcopy(opt.state_dict()), rng.get_state()
    results = []
    for schedule, length in SCHEDULES.items():
        history, best = prefix[0].copy(), prefix[1]
        net.load_state_dict(branch[0])
        opt.load_state_dict(deepcopy(branch[1]))
        rng.set_state(branch[2])
        for epoch in range(BRANCH+1, length+1):
            train_epoch(net, opt, train, rng, epoch + (WARMUP if schedule == "matched" else 0))
            record(epoch, schedule)
        _, epoch, weights = best
        row = save(out, schedule, seed, epoch, net, weights, source["sha256"])
        row.update(history=history, validation=history[epoch])
        b.write(out / f"{schedule}-{seed}.json", row)
        results.append(row)
    return results


def train(folder, path, device, destination):
    b.configure(device)
    if b.digest(path) != b.CHECKSUM:
        raise ValueError("Archive changed")
    fits, _ = regional_lock(folder, folder / "regional")
    rules = [tuple(r) for r in b.read(folder / "plan.json")["rules"]]
    for row in fits["regional"]:
        _, state = reg.restore(folder / "regional" / row["file"])
        if state["rules"] != rules:
            raise ValueError("Expected the same eight rules")
    out = folder / destination
    out.mkdir(exist_ok=False)
    settings = plan(folder)
    b.write(out / "plan.json", settings)
    start = perf_counter()
    lessons, previous = {}, None
    for stage in drawings.LESSONS:
        previous = teach(out, stage, rules, previous, device)
        lessons[stage] = previous
    print("Drawing lessons complete. Loading MNIST development data.", flush=True)
    with np.load(path, allow_pickle=False) as archive:
        x, y = archive["x_train"], archive["y_train"]
    train_set, validation = [mixed.paired_inputs(x[i], y[i], device) for i in b.split()]
    rows = []
    for source in previous:
        rows.extend(train_digits(out, rules, source, train_set, validation, device))
    choices = {k:max((r for r in rows if r["stage"]==k),
                     key=lambda r:mixed.rank(r["validation"]))["file"] for k in SCHEDULES}
    b.write(out / "selection.json", dict(plan=settings, device=device, torch=str(torch.__version__),
                                        lessons=lessons, runs=rows, chosen_by_validation=choices,
                                        seconds=round(perf_counter()-start,3)))
    print("Selected by validation", choices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path, default=b.ARCHIVE)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out", default="curriculum")
    args = parser.parse_args()
    train(args.folder, args.archive, args.device, args.out)
