"""Run one network or produce a paired comparison on an explicitly reviewed dataset."""
import argparse
import json
from pathlib import Path

import torch

from dataset import digest, reviewed
from network import (Growth, batch, classify, fit, fit_fixed, overlap, restore, targets)
from report import render

FILES = ("adaptive.pt", "fixed32.pt", "matched32.pt")


def progress(row):
    trial = ""
    if row["candidate_iou"] is not None:
        trial = (f"  focus {row['pair']}  same width {row['control_iou']:.3%}"
                 f"  extra neuron {row['candidate_iou']:.3%}")
    print(f"{row['updates']:5} updates  {row['decision']:8}  {row['hidden']:2} neurons"
          f"  validation IoU {row['iou']:.3%}{trial}", flush=True)


def save_model(saved, path, review):
    saved["review"] = review
    with path.open("xb") as f:
        torch.save(saved, f)
    print(f"{saved['name']} selected {saved['hidden']} neurons, {saved['parameters']:,} parameters, "
          f"validation IoU {saved['validation_iou']:.3%} after {saved['updates']} total updates.")
    print(saved["stop"], flush=True)


def load_model(path, review):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["review"] != review:
        raise ValueError(f"{path.name} was trained on a different review")
    if "hidden" not in saved:  # Upgrade metadata only for the previous 32-unit format.
        model = restore(saved)
        saved.update(name="Fixed 32", hidden=model.hidden,
                     parameters=sum(p.numel() for p in model.parameters()),
                     updates=saved["epoch"], stop="Legacy checkpoint. Updates show the selected epoch.",
                     history=[])
    return saved


def cohorts(data, evaluated):
    """Use only validation for the preview. Keep the same drawings for every model."""
    yield "Validation", data["validation"]
    if data.get("validation_noise"):
        yield "Validation noise", data["validation_noise"]
    if not evaluated:
        return
    if data["test"]:
        yield "Clean test", data["test"]
    groups = {h:{} for h in (13,19,23)}
    for item in data["unknown"]:
        code, d, _ = item
        family, height = code.split(".")[0].split("-")
        groups[int(height)][family,d] = item
    pairs = sorted(set.intersection(*(set(g) for g in groups.values())))
    if pairs:
        for h, group in groups.items():
            yield f"Unseen {h} px", [group[p] for p in pairs]
    if data["non_digits"]:
        yield "Random pixels", data["non_digits"]


def pixels(tensor):
    return "".join("1" if p else "0" for p in tensor.flatten().tolist())


@torch.no_grad()
def results(saved_models, data, evaluated):
    ref = targets(data)
    models = [restore(s) for s in saved_models]
    summaries = [{k:v for k,v in s.items() if k != "weights"} for s in saved_models]
    samples = []
    triples = [[] for _ in models]
    for group, items in cohorts(data, evaluated):
        x, labels = batch(items)
        noise = bool((labels == -1).all())
        rows = [dict(id=key, group=group, label=d, bits=bits,
                     target=None if noise else data["targets"][d][2], predictions=[])
                for key,d,bits in items]
        print(group, f"({len(items)} samples)")
        if not noise:
            direct = overlap(x, ref)
            print("  Input match", int((classify(direct)==labels).sum()), "correct, mean overlap",
                  f"{direct.gather(1,labels[:,None]).mean().item():.3%}")
        for i, (model, meta) in enumerate(zip(models, summaries)):
            outputs = model(x) >= 0
            matrix = overlap(outputs, ref)
            winners = classify(matrix, meta["minimum"])
            correct = winners == labels
            if group.startswith("Unseen "):
                triples[i].append(correct)
            if noise:
                print(f"  {meta['name']}  {int(correct.sum())} correctly rejected,"
                      f" {int((~correct).sum())} false digit predictions")
            else:
                iou = matrix.gather(1, labels[:,None]).mean().item()
                print(f"  {meta['name']}  {int(correct.sum())} correct,"
                      f" {int((winners<0).sum())} Unknown, mean overlap {iou:.3%}")
            for j, row in enumerate(rows):
                row["predictions"].append(dict(label=int(winners[j]), bits=pixels(outputs[j]),
                    iou=None if noise else matrix[j,row["label"]].item()))
        samples.extend(rows)
    for meta, size_checks in zip(summaries, triples):
        if size_checks:
            correct = torch.stack(size_checks).all(dim=0)
            meta["all_sizes"] = {"correct": int(correct.sum()), "total": len(correct)}
            print(f"{meta['name']} correct at all three heights {int(correct.sum())}/{len(correct)}")
    return dict(models=summaries, samples=samples, evaluated=evaluated)


def write_report(folder, result):
    name = "final" if result["evaluated"] else "validation"
    html = render(result)
    with (folder / f"{name}.html").open("x", encoding="utf-8") as f:
        f.write(html)
    print("Report saved to", folder / f"{name}.html")


def compare(data, folder, config):
    """Save both baselines and the adaptive run before any test set is scored."""
    if folder.exists():
        raise FileExistsError("Choose a new comparison folder to preserve earlier results.")
    review = digest(data)
    adaptive = fit(data, config, progress)
    folder.mkdir()
    save_model(adaptive, folder / FILES[0], review)
    baseline = fit_fixed(data)
    save_model(baseline, folder / FILES[1], review)
    print("Running fixed 32 with the adaptive search's total update count...", flush=True)
    matched = fit_fixed(data, adaptive["updates"], name="Fixed 32, matched")
    save_model(matched, folder / FILES[2], review)
    result = results([adaptive, baseline, matched], data, evaluated=False)
    (folder / "history.json").write_text(json.dumps(result["models"], indent=2), encoding="utf-8")
    write_report(folder, result)


def evaluate(data, path):
    review = digest(data)
    if path.is_dir():
        if (path / "final.html").exists():
            raise FileExistsError("A final report already exists in this folder.")
        saved_models = [load_model(path / name, review) for name in FILES]
        write_report(path, results(saved_models, data, evaluated=True))
    else:
        results([load_model(path, review)], data, evaluated=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="command", required=True)
    for action, text in [
            ("train","Save one model. Defaults to adaptive growth."),
            ("compare","Train adaptive and fixed models and write a validation report."),
            ("evaluate","Score a frozen checkpoint or comparison folder on held-out examples.")]:
        task = tasks.add_parser(action, help=text)
        task.add_argument("review", type=Path, help="Complete digit-review-25.json export")
        task.add_argument("path", type=Path, help="Checkpoint file or comparison folder")
        if action != "evaluate":
            task.add_argument("--max-hidden", type=int, default=Growth.max_hidden)
            task.add_argument("--budget", type=int, default=Growth.budget, help="Adaptive update limit")
        if action == "train":
            task.add_argument("--fixed32", action="store_true", help="Use the original 200-update baseline")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        data = reviewed(args.review)
        if args.command == "evaluate":
            evaluate(data, args.path)
            return
        config = Growth(max_hidden=args.max_hidden, budget=args.budget)
        if args.command == "compare":
            compare(data, args.path, config)
        else:
            if args.path.exists():
                raise FileExistsError("Choose a new checkpoint path to preserve the earlier run.")
            selected = fit_fixed(data) if args.fixed32 else fit(data, config, progress)
            save_model(selected, args.path, digest(data))
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
