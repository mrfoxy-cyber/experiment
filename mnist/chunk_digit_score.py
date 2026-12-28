"""Verify validation-selected digit predictors, then score the official MNIST test set."""
import numpy as np
import torch

import chunk_digits as cd
from chunk_digits import b, cf, training


def verified(out, archive, device):
    plan = b.read(out/"plan.json")
    record = b.read(out/"selection.json")
    runs = record["runs"]
    if (plan != cd.recipe() or record["plan"] != b.digest(out/"plan.json")
            or record["selected"] != cd.choose(runs)
            or [(r["layout"], r["seed"]) for r in runs] !=
               [(layout, seed) for layout in cd.LAYOUTS for seed in b.SEEDS]):
        raise ValueError("Unexpected model selection plan or history")
    (_, y), (valid, vy) = cd.training_data(archive, device)
    models = {}
    for run in runs:
        file = out/run["file"]
        if b.digest(file) != run["sha256"]:
            raise ValueError("Changed checkpoint")
        m = torch.load(file, map_location="cpu", weights_only=True)
        layout, seed = run["layout"], run["seed"]
        if (m["layout"] != layout or m["seed"] != seed or m["sigma"] != cd.SIGMA
                or m["rule"] != max(cd.RULES, key=run["hits"].get)
                or not torch.isfinite(m["tables"]).all() or len(run["history"]) != 10):
            raise ValueError("Checkpoint metadata or weights changed")
        detail = cd.site_costs(cd.windows(valid, layout), m)
        sites = detail.size(2)
        for digit, row in enumerate(run["history"]):
            observed = float(detail[vy == digit, digit, :, 0].mean())
            if (row["digit"] != digit or len(row["nll"]) != training.EPOCHS
                    or row["train"] != int((y == digit).sum())*sites
                    or row["validation"] != int((vy == digit).sum())*sites
                    or row["epoch"] != 1+int(np.argmin(row["nll"]))
                    or abs(observed-min(row["nll"])) > 1e-4):
                raise ValueError("Validation likelihood or training counts changed")
        if cd.hits(detail.sum(2), vy) != run["hits"]:
            raise ValueError("Validation ranking changed")
        models[layout, seed] = m
    return record, models


def summarize(totals, y):
    order = totals.argsort(dim=1, stable=True)
    truth = y[:, None, None]
    rank = (order == truth).long().argmax(1)+1
    summaries = {}
    for i, rule in enumerate(cd.RULES):
        pred = order[:, 0, i]
        confusion = torch.bincount(y*10+pred, minlength=100).reshape(10, 10)
        summaries[rule] = dict(correct=int((pred == y).sum()), top2=int((rank[:, i] <= 2).sum()),
                               confusion=confusion.tolist(), predicted=confusion.sum(0).tolist())
    return summaries


def comparison(a, d, y):
    right_a, right_d = a == y, d == y
    return dict(both=int((right_a & right_d).sum()), first_only=int((right_a & ~right_d).sum()),
                second_only=int((~right_a & right_d).sum()), neither=int((~right_a & ~right_d).sum()))


@torch.no_grad()
def score(out, archive, device):
    b.configure(device)
    record, models = verified(out, archive, device)
    winners = {layout: cd.choose([r for r in record["runs"] if r["layout"] == layout])
               for layout in cd.LAYOUTS}
    with np.load(archive, allow_pickle=False) as data:
        images = torch.as_tensor(data["x_test"], device=device)
        y = torch.as_tensor(data["y_test"], dtype=torch.long, device=device)
    arrays = dict(truth=y.cpu().numpy())
    results, examples, progress, chosen = [], {}, {}, {}
    for (layout, seed), m in models.items():
        features = cd.windows(cf.chunks(images), layout)
        detail = cd.site_costs(features, m)
        totals = detail.sum(2)
        if not torch.isfinite(totals).all():
            raise ValueError("Nonfinite test scores")
        arrays[f"{layout}_{seed}"] = totals.cpu().numpy()
        metrics = summarize(totals, y)
        print(layout, seed, {rule: values["correct"] for rule, values in metrics.items()})
        results.append(dict(layout=layout, seed=seed, metrics=metrics))
        if winners[layout]["seed"] == seed:
            chosen[layout] = totals.argmin(1)
            progress[layout] = (detail.cumsum(2).argmin(1) == y[:, None, None]).sum(0).tolist()
            examples[layout] = {str(i): detail[i].tolist() for i in [0, 6, 82, 9999]}
    majority = int(torch.bincount(y).max())
    differences = {rule: comparison(chosen["neighbors"][:, i], chosen["rows"][:, i], y)
                   for i, rule in enumerate(cd.RULES)}
    np.savez_compressed(out/"scores.npz", **arrays)
    b.write(out/"results.json", dict(chosen=record["selected"], layouts=winners, runs=results,
            selection=b.digest(out/"selection.json"), scores=b.digest(out/"scores.npz"),
            count=len(y), majority=majority, progress=progress, neighbors_vs_rows=differences,
            references=examples))


if __name__ == "__main__":
    args = training.arguments(__doc__)
    score(args.out, args.archive, args.device)
