"""Verify validation choices before scoring the original, unaugmented test images."""
import numpy as np
import torch

import chunk_accuracy as ex
from chunk_accuracy import b


def verify(out, archive, device):
    record = b.read(out/"selection.json")
    runs = record["runs"]
    expected = [(s, m) for s in b.SEEDS for m in ex.METHODS]
    if (b.read(out/"plan.json") != ex.plan() or record["plan"] != b.digest(out/"plan.json")
            or [(r["seed"], r["method"]) for r in runs] != expected
            or ex.select(runs) != record["selected"]):
        raise ValueError("Changed experiment or selection")
    _, (x, y) = ex.development(archive, device)
    models = {}
    for r in runs:
        path = out/r["file"]
        row = r["selected"]
        if (b.digest(path) != r["sha256"] or row != max(r["history"], key=ex.rank)
                or [p["epoch"] for p in r["history"]] != list(range(1,ex.EPOCHS+1))):
            raise ValueError(f"Changed checkpoint or epoch choice for {path}")
        model = ex.restore(path, device)
        replay = ex.metrics(ex.logits(model, x), y, row["epoch"])
        if replay["correct"] != row["correct"] or abs(replay["loss"] - row["loss"]) > 1e-5:
            raise ValueError(f"Validation replay failed for {path}")
        models[path.name] = model
    return record, models


def paired(new, old, y):
    """Keep predictions across seeds together when resampling a test image."""
    hit, prior = new == y, old == y
    delta = (hit.astype(int)-prior.astype(int)).mean(axis=0)
    values, counts = np.unique(delta, return_counts=True)
    draws = np.random.default_rng(2026).multinomial(len(y), counts/len(y), size=20000)
    interval = np.quantile(100*(draws @ values)/len(y), [.025, .975])
    return dict(fixed=(hit & ~prior).sum(1).tolist(), lost=(prior & ~hit).sum(1).tolist(),
                change_pp=100*delta.mean(), paired_95_pp=interval.tolist())


def compare_shortlist(predictions, y, summary):
    """Compare single validation-selected models on the same images, in original order."""
    prior = b.HERE/"run/chunk-chooser"
    if not (prior/"results.json").exists():
        return None
    info = b.read(prior/"results.json")
    if b.digest(prior/"predictions.npz") != info["predictions"]:
        raise ValueError("Chunk chooser predictions changed")
    with np.load(prior/"predictions.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(y, data["truth"])
        inside = (data["pair"] == y[:,None]).any(axis=1)
        old = data["prediction"] == y
        if np.any(old & ~inside):
            raise ValueError("Expected predictions from the original pair")
    methods = {}
    for method, guesses in predictions.items():
        chosen = summary[method]["selected"]
        i = [f"{method}-{s}.pt" for s in b.SEEDS].index(chosen)
        hit = guesses[i] == y
        methods[method] = dict(recovered_outside=int((hit & ~inside).sum()),
                               fixed=int((hit & ~old).sum()), lost=int((old & ~hit).sum()))
    return dict(source=info["predictions"], correct=int(old.sum()),
                outside=int((~inside).sum()), methods=methods)


def score(out, archive, device):
    b.configure(device)
    record, models = verify(out, archive, device)
    with np.load(archive, allow_pickle=False) as data:
        x, y = data["x_test"], data["y_test"]
    predictions, summary = {}, {}
    for method in ex.METHODS:
        runs = [r for r in record["runs"] if r["method"] == method]
        guesses = np.stack([ex.predict(models[r["file"]], x).cpu().numpy() for r in runs])
        predictions[method] = guesses.astype(np.uint8)
        correct = (guesses == y).sum(1)
        chosen = record["selected"][method]
        summary[method] = dict(parameters=runs[0]["parameters"], selected=chosen,
                               selected_correct=int(correct[[r["file"] for r in runs].index(chosen)]),
                               validation=[r["selected"]["correct"] for r in runs],
                               correct=correct.tolist(), mean_pct=float(correct.mean()*100/len(y)))
    comparisons = {m:paired(predictions["strokes"], p, y)
                   for m,p in predictions.items() if m != "strokes"}
    shortlist = compare_shortlist(predictions, y, summary)
    print(summary, comparisons, sep="\n")
    with (out/"predictions.npz").open("xb") as file:
        np.savez_compressed(file, truth=y, **predictions)
    b.write(out/"results.json", dict(selection=b.digest(out/"selection.json"),
            predictions=b.digest(out/"predictions.npz"), seeds=list(b.SEEDS),
            count=len(y), methods=summary, strokes_vs=comparisons, shortlist=shortlist))


if __name__ == "__main__":
    args = ex.arguments()
    score(args.out, args.archive, args.device)
