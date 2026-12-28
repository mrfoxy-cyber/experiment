"""Evaluate the locked mixed-size runs. Keep single-size trials as paired controls."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import benchmark as b
import mixed
from score_mnist import verify_selection

NAMES = {"original": "28 only", "enlarged": "28 then 56 only",
         "continue": "28 then both sizes", "scratch": "Both sizes from the start"}
MEASURES = ("correct28", "correct56", "both", "only28", "only56", "neither")


def lock(folder, out):
    original = verify_selection(folder)
    parents = {row["seed"]: row for row in original["runs"] if row["kind"] == "joint_28"}
    selection = b.read(out / "selection.json")
    plan = selection["plan"]
    rows = selection["runs"]
    if (plan != b.read(out / "plan.json") or plan["code"] != b.digest(Path(mixed.__file__))
            or plan["epochs"] != mixed.SCHEDULES or plan["archive"] != b.CHECKSUM
            or plan["seeds"] != list(b.SEEDS) or plan["split_seed"] != b.SPLIT_SEED):
        raise ValueError("Mixed training plan mismatch")
    if [(r["mode"], r["seed"]) for r in rows] != [(m,s) for m in mixed.SCHEDULES for s in b.SEEDS]:
        raise ValueError("Incomplete selection")
    for row in rows:
        mode = row["mode"]
        parent = parents[row["seed"]]
        h = row["history"]
        epoch = max(range(len(h)), key=lambda j: mixed.rank(h[j]))
        if (len(h) != mixed.SCHEDULES[mode]+1 or row["epoch"] != epoch or row["validation"] != h[epoch]
                or row["params"] != plan["params"] or row["sha256"] != b.digest(out / row["file"])
                or row["parent"] != (parent["sha256"] if mode=="continue" else None)):
            raise ValueError("Selection or checkpoint mismatch")
        net, state = b.restore(out / row["file"], "cpu")
        base, prior = b.restore(folder / parent["file"], "cpu")
        if (any(state[k] != row[k] for k in ("seed","mode","epoch","parent"))
                or state["rules"] != prior["rules"] or state["input_sizes"] != [28,56]
                or mixed.architecture(net) != mixed.architecture(base)
                or [(k,v.shape) for k,v in net.state_dict().items()] !=
                   [(k,v.shape) for k,v in base.state_dict().items()]):
            raise ValueError("Architecture changed")
    # Pick a representative checkpoint before scoring any test images.
    winner = max(rows, key=lambda r:mixed.rank(r["validation"]))
    return selection, winner["file"]


def summarize(y, predictions):
    rows = []
    for mode in NAMES:
        for i, seed in enumerate(b.SEEDS):
            p, q = predictions[mode][i]
            result = mixed.counts(y, p, q)
            if result["both"]+result["only28"]+result["only56"]+result["neither"] != len(y):
                raise ValueError("Not all pairs were counted")
            rows.append(dict(mode=mode, seed=seed, **result))
    summary = []
    for mode, name in NAMES.items():
        subset = [r for r in rows if r["mode"] == mode]
        acc = {k:round(sum(r[k] for r in subset)*100/(len(y)*len(subset)), 5) for k in MEASURES}
        summary.append(dict(mode=mode, training=name, **acc))
    return rows, summary


def controls(folder, y):
    with np.load(folder / "predictions.npz", allow_pickle=False) as p, \
         np.load(folder / "larger_frames.npz", allow_pickle=False) as big, \
         np.load(folder / "relearn56/predictions.npz", allow_pickle=False) as last:
        for a in (p, big, last):
            np.testing.assert_array_equal(y, a["truth"])
        original = np.stack((p["joint_28"], big["joint_28_enlarged56"]), axis=1)
        enlarged = np.stack((last["native28"], last["enlarged56"]), axis=1)
    old = [r for r in b.read(folder / "results.json")["runs"] if r["kind"] == "joint_28"]
    late = b.read(folder / "relearn56/results.json")
    for i, seed in enumerate(b.SEEDS):
        assert old[i]["seed"] == late[i]["seed"] == seed
        assert old[i]["sha256"] == late[i]["parent"]
        assert late[i]["sha256"] == b.digest(folder / "relearn56" / late[i]["file"])
        assert (original[i,0]==y).sum() == old[i]["test"]["correct"]
        assert (original[i,1]==y).sum() == old[i]["enlarged56"]["correct"]
        assert (enlarged[i,0]==y).sum() == late[i]["native28"]
        assert (enlarged[i,1]==y).sum() == late[i]["enlarged56"]
    return dict(original=original, enlarged=enlarged)


@torch.no_grad()
def score(folder, path, device, destination):
    b.configure(device)
    out = folder / destination
    selection, choice = lock(folder, out)
    print("Selected on validation", choice, flush=True)
    if b.digest(path) != b.CHECKSUM:
        raise ValueError("Expected the original MNIST archive")
    with np.load(path, allow_pickle=False) as archive:
        x, y = archive["x_test"], archive["y_test"]
    assert x.shape == (10000, 28, 28) and y.shape == (10000,)
    predictions = controls(folder, y)
    test = mixed.paired_inputs(x, y, device)
    for mode in mixed.SCHEDULES:
        values = []
        for row in selection["runs"]:
            if row["mode"] != mode:
                continue
            net, state = b.restore(out / row["file"], device)
            result, pred = mixed.measure(net, test, state["targets"].to(device))
            print(row["file"], row["epoch"], result, flush=True)
            values.append(pred)
        predictions[mode] = np.asarray(values)
    rows, summary = summarize(y, predictions)
    with (out / "predictions.npz").open("xb") as file:
        np.savez_compressed(file, truth=y, **predictions)
    with (out / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Training", "Seed", "28 accuracy (%)", "56 accuracy (%)", "Both correct (%)",
                         "Only 28 correct (%)", "Only 56 correct (%)", "Neither correct (%)"])
        for avg in summary:
            writer.writerow([avg["training"], "Mean", *(avg[k] for k in MEASURES)])
            for r in rows:
                if r["mode"] == avg["mode"]:
                    writer.writerow([avg["training"], r["seed"], *(r[k]/100 for k in MEASURES)])
            print(avg)
    b.write(out / "results.json", dict(chosen_by_validation=choice, test_images=len(y),
                                       runs=rows, mean_pct=summary,
                                       selection_hash=b.digest(out / "selection.json"),
                                       predictions_hash=b.digest(out / "predictions.npz")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path, default=b.ARCHIVE)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out", default="mixed")
    args = parser.parse_args()
    score(args.folder, args.archive, args.device, args.out)

