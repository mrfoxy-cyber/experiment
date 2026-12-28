"""Evaluate the three validation-selected regional fits against matched mixed runs."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import benchmark as b
import mixed
from mixed_score import MEASURES
import native
import regional as reg

METRICS = ("correct28", "correct56", "both")
MODELS = ("global", "regional")


def lock(folder, out):
    original, old_choice = reg.baseline(folder)
    selected = b.read(out / "selection.json")
    runs, plan = selected["runs"], selected["plan"]
    if (plan != b.read(out / "plan.json") or plan["baseline"] != b.digest(folder / "mixed/selection.json")
            or plan["code"] != b.digest(Path(reg.__file__)) or plan["archive"] != b.CHECKSUM
            or plan["seeds"] != list(b.SEEDS) or plan["split_seed"] != b.SPLIT_SEED
            or plan["epochs"] != b.EPOCHS or plan["batch_pairs"] != b.BATCH
            or plan["params"] != reg.PARAMS or plan["signals"] != reg.SIGNALS
            or plan["pooling"] != [2, 2] or plan["sizes"] != [28, 56]
            or plan["objective_weights"] != [.5, .5]):
        raise ValueError("Unexpected training plan")
    if [r["seed"] for r in runs] != list(b.SEEDS):
        raise ValueError("Incomplete regional training")
    for row, base in zip(runs, original, strict=True):
        history = row["history"]
        epoch = max(range(len(history)), key=lambda i: mixed.rank(history[i]))
        checkpoint = out / row["file"]
        if (len(history) != b.EPOCHS + 1 or row["epoch"] != epoch or row["validation"] != history[epoch]
                or row["params"] != reg.PARAMS or b.digest(checkpoint) != row["sha256"]):
            raise ValueError("Checkpoint or validation selection changed")
        net, state = reg.restore(checkpoint)
        _, prior = b.restore(folder / "mixed" / base["file"], "cpu")
        if (state["seed"] != row["seed"] or state["epoch"] != epoch or state["rules"] != prior["rules"]
                or state["pooling"] != plan["pooling"] or state["input_sizes"] != plan["sizes"]
                or sum(p.numel() for p in net.parameters()) != reg.PARAMS):
            raise ValueError("Unexpected model")
    choice = max(runs, key=lambda r: mixed.rank(r["validation"]))["file"]
    if selected["chosen_by_validation"] != choice:
        raise ValueError("Choice changed after validation")
    return dict(zip(MODELS, (original, runs))), dict(zip(MODELS, (old_choice, choice)))


def transitions(before, after):
    fixed = int((~before & after).sum())
    lost = int((before & ~after).sum())
    return dict(fixed=fixed, lost=lost, net=fixed-lost)


def summarize(y, predictions, models=MODELS):
    before, after = models
    runs = []
    for i, seed in enumerate(b.SEEDS):
        counts, correct = {}, {}
        for model in models:
            pred = predictions[model][i]
            counts[model] = mixed.counts(y, *pred)
            ok = pred == y
            correct[model] = (ok[0], ok[1], ok.all(axis=0))
        changes = {metric: transitions(a, z) for metric, a, z in
                   zip(METRICS, correct[before], correct[after], strict=True)}
        runs.append(dict(seed=seed, counts=counts, changes=changes))
    means = {model: {key: sum(row["counts"][model][key] for row in runs) * 100 /
                     (len(runs)*len(y)) for key in METRICS} for model in models}
    return runs, means


def write_csv(out, runs, means, n, models=MODELS):
    with (out / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Seed", "Measure", *(m.title()+" (%)" for m in models), "Change (pp)",
                         "Corrected", "New errors", "Net correct"])
        for key, label in zip(METRICS, ("28 x 28", "56 x 56", "Both sizes"), strict=True):
            for row in [None, *runs]:
                if row is None:
                    seed = "Mean"
                    a, z = [means[m][key] for m in models]
                    delta = [np.mean([r["changes"][key][k] for r in runs]) for k in ("fixed", "lost", "net")]
                else:
                    seed = row["seed"]
                    a, z = [100 * row["counts"][m][key] / n for m in models]
                    delta = [row["changes"][key][k] for k in ("fixed", "lost", "net")]
                writer.writerow([seed, label, *(round(float(v), 5) for v in [a, z, z-a, *delta])])


@torch.inference_mode()
def score(folder, path, device, destination):
    b.configure(device)
    out = folder / destination
    fits, choices = lock(folder, out)
    print("Selected by validation", choices, flush=True)
    source = folder / "mixed"
    prior = b.read(source / "results.json")
    if (b.digest(path) != b.CHECKSUM or prior["predictions_hash"] != b.digest(source / "predictions.npz")
            or prior["selection_hash"] != b.digest(source / "selection.json")):
        raise ValueError("Input data changed")
    with np.load(path, allow_pickle=False) as archive:
        x, y = archive["x_test"], archive["y_test"]
        vi = b.split()[1]
        vx, vy = archive["x_train"][vi], archive["y_train"][vi]
    with np.load(source / "predictions.npz", allow_pickle=False) as old:
        np.testing.assert_array_equal(y, old["truth"])
        saved = old["scratch"]
    validation = mixed.paired_inputs(vx, vy, device)
    test = mixed.paired_inputs(x, y, device)
    predictions = {}
    for model in MODELS:
        values = []
        for i, row in enumerate(fits[model]):
            if model == "global":
                net, _ = b.restore(source / row["file"], device)
            else:
                net, _ = reg.restore(out / row["file"], device)
            valid, _ = mixed.measure(net, validation, None)
            if any(valid[k] != row["validation"][k] for k in MEASURES):
                raise ValueError("Validation counts did not replay")
            _, pred = mixed.measure(net, test, None)
            if model == "global":
                np.testing.assert_array_equal(pred, saved[i])
            else:
                # Replay raw images through the public inference interface.
                for view, expected in zip(test, pred, strict=True):
                    actual = native.predict(net, view["gray"].cpu(), batch_size=b.BATCH)
                    np.testing.assert_array_equal(actual.numpy(), expected)
            values.append(pred)
            print(model, row["seed"], mixed.counts(y, *pred), "verified", flush=True)
        predictions[model] = np.asarray(values, dtype=np.uint8)
    runs, means = summarize(y, predictions)
    with (out / "predictions.npz").open("xb") as file:
        np.savez_compressed(file, truth=y, **predictions)
    write_csv(out, runs, means, len(y))
    b.write(out / "results.json", dict(chosen_by_validation=choices, test_images=len(y),
                                       runs=runs, mean_pct=means,
                                       predictions_hash=b.digest(out / "predictions.npz"),
                                       selection_hash=b.digest(out / "selection.json")))
    print(means)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path, default=b.ARCHIVE)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out", default="regional")
    args = parser.parse_args()
    score(args.folder, args.archive, args.device, args.out)
