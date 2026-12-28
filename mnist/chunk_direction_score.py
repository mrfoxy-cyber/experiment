"""Replay validation, freeze the pooling choice, then compare the same 10,000 digits."""
import numpy as np
import torch

import chunk_direction_train as train
from chunk_direction_train import b, dirs, SIGMA, training, SOURCE
from chunk_digits import cf


def verified(out, archive, device):
    record = b.read(out/"selection.json")
    runs = record["runs"]
    if (b.read(out/"plan.json") != train.recipe() or record["plan"] != b.digest(out/"plan.json")
            or record["selected"] != train.select(runs) or [r["seed"] for r in runs] != list(b.SEEDS)
            or record["control"] != b.digest(out/"control.pt")):
        raise ValueError("Changed experiment, model selection or training settings")
    _, (grid, labels) = dirs.cd.training_data(archive, device)
    models = {}
    for run in runs:
        file = out/run["file"]
        if b.digest(file) != run["sha256"]:
            raise ValueError("Changed weights")
        w = torch.load(file, map_location="cpu", weights_only=True)
        if (not torch.equal(w[0], train.previous(run["seed"])) or not torch.isfinite(w).all()
                or run["validation"] != train.validate(grid, labels, w, run["history"])):
            raise ValueError("Failed to replay original or directional networks")
        models[run["seed"]] = w
    extra = torch.load(out/"control.pt", map_location="cpu", weights_only=True)
    logs = dirs.log_density(grid, "above_left", extra)
    for digit in range(10):
        nll = -float(logs[labels == digit, digit].mean())
        if not np.isfinite(nll) or abs(nll-min(record["control_history"][digit])) > 1e-4:
            raise ValueError("Control checkpoint does not match validation")
    return record["selected"], models, extra


def stats(scores, y):
    order = scores.argsort(dim=1, descending=True, stable=True)
    confusion = torch.bincount(y*10+order[:, 0], minlength=100).reshape(10,10)
    return dict(correct=int(confusion.trace()), top2=int((order[:, :2] == y[:, None]).any(1).sum()),
                confusion=confusion.tolist())


def paired(new, old, y):
    """Resample the paired win/loss/tie outcome of a whole test digit."""
    a, d = new.argmax(1) == y, old.argmax(1) == y
    fixed, lost = int((a & ~d).sum()), int((d & ~a).sum())
    n = len(y)
    probs = np.array([fixed, lost, n-fixed-lost])/n
    draws = np.random.default_rng(2026).multinomial(n, probs, size=20000)
    bounds = np.quantile((draws[:,0]-draws[:,1])*100/n, [.025,.975])
    return dict(fixed=fixed, lost=lost, change_pp=(fixed-lost)*100/n, interval=bounds.tolist())


@torch.no_grad()
def score(out, archive, device):
    b.configure(device)
    chosen, models, extra = verified(out, archive, device)
    # Store self-contained CPU checkpoints before opening the test split.
    export = {}
    for group, names in dirs.GROUPS.items():
        tables = models[chosen["seed"]][[dirs.DIRECTIONS.index(d) for d in names]]
        file = out/f"{group}.pt"
        torch.save(dict(tables=tables, directions=names, pool=chosen["pools"][group],
                        seed=chosen["seed"], sigma=SIGMA), file)
        export[group] = b.digest(file)
    reference = b.read(SOURCE/"results.json")
    if (reference["scores"] != b.digest(SOURCE/"scores.npz")
            or reference["selection"] != b.digest(SOURCE/"selection.json")):
        raise ValueError("Changed reference results")
    with np.load(archive, allow_pickle=False) as data:
        grid = cf.chunks(torch.as_tensor(data["x_test"], device=device))
        y = torch.as_tensor(data["y_test"], dtype=torch.long, device=device)
    arrays = dict(truth=y.cpu().numpy())
    summaries, controls, checks = [], [], {}
    for seed, tables in models.items():
        logs = torch.stack([dirs.log_density(grid, d, w) for d,w in zip(dirs.DIRECTIONS, tables, strict=True)])
        if not torch.isfinite(logs).all():
            raise ValueError("Nonfinite directional density")
        controls.append(logs[0].clone())
        totals = {d:v.sum(-1) for d,v in zip(dirs.DIRECTIONS, logs, strict=True)}
        with np.load(SOURCE/"scores.npz", allow_pickle=False) as z:
            prev = torch.as_tensor(z[f"neighbors_{seed}"][:,:,0], device=device)
            np.testing.assert_array_equal(z["truth"], arrays["truth"])
            if not torch.equal(prev.argmin(1), totals["above_left"].argmax(1)):
                raise ValueError("Previous recognizer gave different labels")
        for group, block in zip(("corners","axes"), logs.split(4), strict=True):
            for pool in dirs.POOLS:
                totals[f"{group}_{pool}"] = dirs.combine(block, pool).sum(-1)
        if seed == chosen["seed"]:
            checks = {str(i): logs[:, i].tolist() for i in [0,6,82,9999]}
            main = totals
        for key, values in totals.items():
            arrays[f"{seed}_{key}"] = values.cpu().numpy()
        metrics = {k:stats(s,y) for k,s in totals.items()}
        print(seed, {k:v["correct"] for k,v in metrics.items()})
        summaries.append(dict(seed=seed, metrics=metrics))
    controls.append(dirs.log_density(grid, "above_left", extra))
    comparisons, control_scores = {}, {}
    for pool in dirs.POOLS:
        control = dirs.combine(torch.stack(controls), pool).sum(-1)
        arrays[f"control_{pool}"] = control.cpu().numpy()
        control_scores[pool] = stats(control, y)
        for group in dirs.GROUPS:
            key = f"{group}_{pool}"
            comparisons[key] = dict(baseline=paired(main[key], main["above_left"], y),
                                    control=paired(main[key], control, y))
    print("Paired changes", comparisons)
    np.savez_compressed(out/"scores.npz", **arrays)
    b.write(out/"results.json", dict(selected=chosen, runs=summaries, control=control_scores,
            comparisons=comparisons, selection=b.digest(out/"selection.json"),
            exports=export, scores=b.digest(out/"scores.npz"), references=checks))


if __name__ == "__main__":
    args = training.arguments(__doc__)
    score(args.out, args.archive, args.device)
