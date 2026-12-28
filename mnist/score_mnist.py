"""Score the complete, locked set of checkpoints on the official MNIST test split."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from benchmark import (ARCHIVE, CHECKSUM, DESIGNS as ORIGINAL, EPOCHS, SEEDS, configure,
                       digest, evaluate, inputs, read, restore, split, write)
import native

DESIGNS = {**ORIGINAL, **native.VARIANTS}


def verify_selection(folder):
    log = read(folder / "selection.json")
    plan = log["plan"]
    if plan != read(folder / "plan.json") or plan["code"] != digest(Path(__file__).with_name("benchmark.py")):
        raise ValueError("The training code or plan changed")
    if plan["archive"] != CHECKSUM or plan["designs"] != ORIGINAL or plan["seeds"] != list(SEEDS):
        raise ValueError("Unexpected experiment")
    addition = read(folder / "native/selection.json")
    more = addition["plan"]
    if (more != read(folder / "native/plan.json") or more["designs"] != native.VARIANTS
            or more["native_code"] != digest(Path(native.__file__))
            or any(more[k] != v for k, v in plan.items() if k != "designs")):
        raise ValueError("Native experiment changed")
    log["runs"].extend(addition["runs"])
    log["seconds"] += addition["seconds"]
    log["plan"] = dict(more, designs=DESIGNS, input_size="per design")
    with np.load(folder / "indices.npz", allow_pickle=False) as indices:
        for key, ids in zip(("train", "validation"), split(), strict=True):
            np.testing.assert_array_equal(indices[key], ids)
    if [(r["kind"], r["seed"]) for r in log["runs"]] != [(k, s) for k in DESIGNS for s in SEEDS]:
        raise ValueError("Missing or repeated runs")
    for r in log["runs"]:
        h = r["history"]
        best = max(range(len(h)), key=lambda i: (h[i]["correct"], -h[i]["loss"]))
        if len(h) != EPOCHS or r["epoch"] != best+1 or r["validation"] != h[best]:
            raise ValueError("Validation selection mismatch")
        if digest(folder / r["file"]) != r["sha256"]:
            raise ValueError(f'Checkpoint changed: {r["file"]}')
    return log


def matrix(y, p):
    return np.bincount(y.astype(np.int64)*10 + p, minlength=100).reshape(10, 10)


def paired(y, before, after):
    a, b = before == y, after == y
    fixes = int((~a & b).sum())
    losses = int((a & ~b).sum())
    return dict(fixed=fixes, lost=losses, net=fixes-losses)


def collisions(bits, y):
    """Count conflicting labels within identical 35-bit test inputs after scoring."""
    packed = np.packbits(bits, axis=1)
    _, index = np.unique(packed, axis=0, return_inverse=True)
    counts = np.zeros((int(index.max())+1, 10), dtype=int)
    np.add.at(counts, (index, y), 1)
    disagreements = counts.sum(1) - counts.max(1)
    mixed = disagreements > 0
    examples = []
    for group in np.argsort(-disagreements, kind="stable"):
        ids = np.flatnonzero(index == group)
        raster = bits[ids[0]]
        if not mixed[group] or not raster.any():
            continue
        top = np.argsort(-counts[group], kind="stable")[:2]
        examples.append(dict(bits=raster.astype(int).tolist(),
                             indices=[int(ids[y[ids] == d][0]) for d in top],
                             counts=counts[group].tolist()))
        if len(examples) == 3:
            break
    return dict(unique=len(counts), blank=int((~bits.any(1)).sum()), mixed=int(mixed.sum()),
                affected=int(counts[mixed].sum()), minimum_errors=int(disagreements.sum()),
                examples=examples)


def summarize(rows, y, predictions):
    result = []
    for kind, name in DESIGNS.items():
        group = [r for r in rows if r["kind"] == kind]
        counts = [r["test"]["correct"] for r in group]
        times = [r["seconds"] for r in group]
        if kind == "patch":
            times = [s+r["seconds"] for s, r in zip(times, [r for r in rows if r["kind"] == "spatial32"], strict=True)]
        result.append(dict(kind=kind, name=name, parameters=group[0]["params"],
                           trainable=group[0]["trainable"],
                           train_pct=round(float(np.mean([r["train"]["correct"] for r in group]))/500, 4),
                           validation_pct=round(float(np.mean([r["validation"]["correct"] for r in group]))/100, 4),
                           test_pct=round(float(np.mean(counts))/100, 4),
                           sd_pp=round(float(np.std(counts, ddof=1))/100, 4),
                           min_pct=min(counts)/100, max_pct=max(counts)/100,
                           seconds=round(float(np.mean(times)), 3),
                           **{f"correct_{s}": c for s, c in zip(SEEDS, counts, strict=True)}))
    result.sort(key=lambda r: -r["test_pct"])
    pairs = []
    for a, b in [("lab_binary", "lab_gray"), ("lab_gray", "full8"), ("shape7", "shape32"),
                 ("spatial32", "patch"), ("spatial32", "spatial33"), ("spatial32", "spatial35"),
                 ("binary35", "spatial35"), ("spatial35", "hidden"), ("hidden", "fixed_out"),
                 ("fixed_out", "joint"), ("hidden", "joint"), ("spatial35", "joint"),
                 ("joint", "cnn"), ("spatial35", "spatial35_28"), ("hidden", "hidden_28"),
                 ("joint", "joint_28"), ("spatial35_28", "hidden_28"),
                 ("hidden_28", "joint_28"), ("joint_28", "cnn")]:
        changes = [paired(y, predictions[a][i], predictions[b][i]) for i in range(len(SEEDS))]
        pairs.append(dict(before=a, after=b, changes=changes,
                          delta_pp=round(float(np.mean([c["net"] for c in changes]))/100, 4)))
    return result, pairs


@torch.no_grad()
def test(folder, path, device):
    configure(device)
    log = verify_selection(folder)
    if digest(path) != CHECKSUM:
        raise ValueError("Archive changed")
    with np.load(path, allow_pickle=False) as data:
        images, y = data["x_test"], data["y_test"]
    if images.shape != (10000, 28, 28) or y.shape != (10000,):
        raise ValueError("Unexpected test set")
    batch = inputs(images, y, device)
    original_size = native.inputs(images, y, device)
    predictions = {k: [] for k in DESIGNS}
    for r in log["runs"]:
        net, state = restore(folder / r["file"], device)
        if (state["kind"] != r["kind"].removesuffix("_28")
                or any(state[k] != r[k] for k in ("seed", "epoch"))):
            raise ValueError("Wrong saved model")
        data = original_size if r["kind"] in native.VARIANTS else batch
        stats, p = evaluate(net, state["kind"], data, state["targets"].to(device))
        p = p.cpu().numpy().astype("uint8")
        cm = matrix(y, p)
        assert cm.trace() == stats["correct"] and cm.sum() == len(y)
        predictions[r["kind"]].append(p)
        r.update(test=stats, confusion=cm.tolist())
        print(r["file"], stats["correct"], flush=True)
    summary, pairs = summarize(log["runs"], y, predictions)
    # Separate diagnostics. No refitting or checkpoint changes between input sizes.
    frames = {}
    x = original_size["gray"].cpu()
    for mode in ("padded40", "enlarged56"):
        changed = (torch.nn.functional.pad(x, (6, 6, 6, 6)) if mode == "padded40" else
                   torch.nn.functional.interpolate(x[:, None], scale_factor=2,
                                                    mode="bilinear", align_corners=False)[:, 0])
        d = native.inputs(changed, y, device)
        for r in log["runs"]:
            key = r["kind"]
            if key not in native.VARIANTS:
                continue
            net, state = restore(folder / r["file"], device)
            stats, p = evaluate(net, state["kind"], d, state["targets"].to(device))
            p = p.cpu().numpy().astype("uint8")
            frames.setdefault(key+"_"+mode, []).append(p)
            before = predictions[key][SEEDS.index(r["seed"])]
            r[mode] = dict(correct=stats["correct"], changed=int((p != before).sum()),
                           **paired(y, before, p))
            print(mode, r["file"], stats["correct"], flush=True)
    with (folder / "larger_frames.npz").open("xb") as file:
        np.savez_compressed(file, truth=y, **frames)
    compression = collisions(batch["bits"].cpu().numpy().astype(bool), y)
    assert all(r["test"]["correct"] <= len(y)-compression["minimum_errors"]
               for r in log["runs"] if r["kind"] == "lab_binary")
    with (folder / "predictions.npz").open("xb") as file:
        np.savez_compressed(file, truth=y, **predictions)
    with (folder / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    write(folder / "results.json", dict(summary=summary, pairs=pairs, compression=compression, **log))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    test(args.folder, args.archive, args.device)
