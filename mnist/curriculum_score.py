"""Replay every stage and score both fixed comparisons on the same MNIST digits."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import benchmark as b
import curriculum as c
import drawing_lessons as drawings
import mixed
import native
import regional as reg
import regional_score as comparison


def lock(folder, out):
    parents, choices = comparison.lock(folder, folder / "regional")
    selected = b.read(out / "selection.json")
    plan = selected["plan"]
    if plan != c.plan(folder) or plan != b.read(out / "plan.json"):
        raise ValueError("Curriculum plan changed")
    if [(r["seed"], r["stage"]) for r in selected["runs"]] != [
            (s, k) for s in b.SEEDS for k in c.SCHEDULES]:
        raise ValueError("Expected both schedules for every seed")
    fits = {"regional": parents["regional"]}
    chosen = {"regional": choices["regional"]}
    for kind in c.SCHEDULES:
        fits[kind] = [r for r in selected["runs"] if r["stage"] == kind]
        winner = max(fits[kind], key=lambda r: mixed.rank(r["validation"]))
        chosen[kind] = winner["file"]
        if chosen[kind] != selected["chosen_by_validation"][kind]:
            raise ValueError("Validation selection mismatch")
    for stage in drawings.LESSONS:
        if selected["lessons"][stage] != b.read(out / f"{stage}.json"):
            raise ValueError("Lesson record changed")
    for i, seed in enumerate(b.SEEDS):
        _, old = reg.restore(folder / "regional" / fits["regional"][i]["file"])
        parent = None
        for stage in (*drawings.LESSONS, *c.SCHEDULES):
            lesson = stage in drawings.LESSONS
            row = selected["lessons"][stage][i] if lesson else fits[stage][i]
            file = out / row["file"]
            if (row["seed"] != seed or row["stage"] != stage or row["parent"] != parent
                    or b.digest(file) != row["sha256"]):
                raise ValueError("Checkpoint or transfer source changed")
            net, state = reg.restore(file)
            if (any(state[k] != row[k] for k in ("seed", "epoch", "stage", "parent"))
                    or any(state[k] != old[k] for k in ("rules", "pooling", "input_sizes"))
                    or sum(p.numel() for p in net.parameters()) != reg.PARAMS):
                raise ValueError("Unexpected architecture or metadata")
            if lesson:
                if row["epoch"] != 1:
                    raise ValueError("Unexpected lesson length")
                parent = row["sha256"]
            else:
                h = row["history"]
                epoch = max(range(len(h)), key=lambda j: mixed.rank(h[j]))
                if (len(h) != c.SCHEDULES[stage]+1 or row["epoch"] != epoch or row["validation"] != h[epoch]
                        or row != b.read(file.with_suffix(".json"))):
                    raise ValueError("Digit checkpoint selection mismatch")
        if fits["matched"][i]["history"][:c.BRANCH+1] != fits["extended"][i]["history"][:c.BRANCH+1]:
            raise ValueError("Schedules disagree before the branch")
    return fits, chosen, selected["lessons"]


def check_metric(actual, expected):
    if any(actual[k] != expected[k] for k in comparison.METRICS):
        raise ValueError("Validation accuracy did not replay")


def verify_lessons(out, lessons, device):
    for stage in drawings.LESSONS:
        x, y = drawings.generate(stage, "validation", device)
        pair = mixed.paired_inputs(x, y, device)
        with np.load(out / f"{stage}.npz", allow_pickle=False) as samples:
            np.testing.assert_array_equal(x[:100], samples["images"])
            np.testing.assert_array_equal(y[:100], samples["labels"])
            for i, row in enumerate(lessons[stage]):
                net, state = reg.restore(out / row["file"], device)
                parent = None if stage == "strokes" else out / lessons["strokes"][i]["file"]
                initial = c.initialize(row["seed"], state["rules"], parent).to(device)
                check_metric(mixed.measure(initial, pair, None)[0], row["before"])
                stat, pred = mixed.measure(net, pair, None)
                check_metric(stat, row["validation"])
                np.testing.assert_array_equal(np.asarray(pred)[:, :100], samples["seed"+str(row["seed"])])
        print("Verified held-out", stage, flush=True)


def results(y, predictions):
    trials = {}
    for kind in c.SCHEDULES:
        rows, means = comparison.summarize(y, predictions, ("regional", kind))
        trials[kind] = dict(runs=rows, mean_pct=means)
    return trials


def write_csv(out, trials, n):
    with (out / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Schedule", "Seed", "Measure", "Regional (%)", "Curriculum (%)",
                         "Change (percentage points)", "Fixed", "Lost", "Net correct"])
        for kind, trial in trials.items():
            for key, label in zip(comparison.METRICS, ("28 x 28", "56 x 56", "Both sizes"), strict=True):
                values = []
                for r in trial["runs"]:
                    a, z = [r["counts"][m][key] for m in ("regional", kind)]
                    d = r["changes"][key]
                    values.append([100*a/n, 100*z/n, 100*(z-a)/n, d["fixed"], d["lost"], d["net"]])
                for seed, row in zip(("Mean", *b.SEEDS), (np.mean(values, axis=0), *values), strict=True):
                    writer.writerow([kind, seed, label, *(round(float(v), 5) for v in row)])


@torch.inference_mode()
def score(folder, path, device, destination):
    b.configure(device)
    out = folder / destination
    fits, chosen, lessons = lock(folder, out)
    print("Selected before testing", chosen, flush=True)
    verify_lessons(out, lessons, device)
    source = folder / "regional"
    prior = b.read(source / "results.json")
    if (b.digest(path) != b.CHECKSUM or prior["predictions_hash"] != b.digest(source / "predictions.npz")
            or prior["selection_hash"] != b.digest(source / "selection.json")):
        raise ValueError("Input data changed")
    with np.load(path, allow_pickle=False) as data:
        vi = b.split()[1]
        valid = mixed.paired_inputs(data["x_train"][vi], data["y_train"][vi], device)
        x, y = data["x_test"], data["y_test"]
    with np.load(source / "predictions.npz", allow_pickle=False) as previous:
        np.testing.assert_array_equal(y, previous["truth"])
        original = previous["regional"]
    test = mixed.paired_inputs(x, y, device)
    predictions = {}
    for kind, rows in fits.items():
        values = []
        for i, row in enumerate(rows):
            net, _ = reg.restore((source if kind == "regional" else out) / row["file"], device)
            check_metric(mixed.measure(net, valid, None)[0], row["validation"])
            stat, pred = mixed.measure(net, test, None)
            if kind == "regional":
                np.testing.assert_array_equal(pred, original[i])
            else:
                for view, expected in zip(test, pred, strict=True):
                    p = native.predict(net, view["gray"].cpu(), batch_size=b.BATCH)
                    np.testing.assert_array_equal(p.numpy(), expected)
            values.append(pred)
            print(kind, row["seed"], stat, "verified", flush=True)
        predictions[kind] = np.asarray(values, dtype="uint8")
    trials = results(y, predictions)
    with (out / "predictions.npz").open("xb") as file:
        np.savez_compressed(file, truth=y, **predictions)
    write_csv(out, trials, len(y))
    b.write(out / "results.json", dict(chosen_by_validation=chosen, test_images=len(y),
                                       trials=trials, selection_hash=b.digest(out / "selection.json"),
                                       predictions_hash=b.digest(out / "predictions.npz")))
    for kind, trial in trials.items():
        print(kind, trial["mean_pct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path, default=b.ARCHIVE)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out", default="curriculum")
    args = parser.parse_args()
    score(args.folder, args.archive, args.device, args.out)
