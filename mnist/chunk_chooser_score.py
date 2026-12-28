"""Replay all validation choices, then count fixes and lost first choices on MNIST."""
import numpy as np
import torch

import chunk_chooser_train as train
from chunk_chooser_train import b, cc, training
from chunk_direction_score import paired


def verify(out, archive, device):
    record = b.read(out/"selection.json")
    runs = record["runs"]
    if (b.read(out/"plan.json") != train.recipe() or record["plan"] != b.digest(out/"plan.json")
            or record["selected"] != train.choose(runs)
            or [(r["method"],r["seed"]) for r in runs] != [(m,s) for m in train.METHODS for s in b.SEEDS]):
        raise ValueError("Changed training settings or selection")
    first = cc.original()
    _, (images, y) = train.read_split(archive, device)
    val = cc.extract(images, first, device)
    if (val.pair == y[:,None]).sum(0).tolist() != record["validation_counts"]:
        raise ValueError("Changed validation pairs")
    models = {}
    for run in runs:
        file = out/run["file"]
        best = run["selected"]
        if (b.digest(file) != run["sha256"] or best != max(run["history"], key=train.rank)
                or [p["epoch"] for p in run["history"]] != list(range(1,train.EPOCHS+1))):
            raise ValueError("Changed second-stage model or epoch selection")
        state = torch.load(file, map_location="cpu", weights_only=True)
        model = dict(first=first, chooser=state, method=run["method"], seed=run["seed"], epoch=best["epoch"])
        replay = train.validate(cc.restore(model,device), val, y, best["epoch"])
        if replay["correct"] != best["correct"] or abs(replay["loss"]-best["loss"]) > 1e-5:
            raise ValueError("Validation mismatch")
        models[run["file"]] = model
    return record, models


def outcomes(pair, final, y):
    if not (pair == final[:,None]).any(1).all():
        raise ValueError("Chooser returned a digit outside the original pair")
    first, second = pair.unbind(1)
    inside = (pair == y[:,None]).any(1)
    changed = final != first
    fixed = (final == y) & changed
    lost = (first == y) & changed
    def counts(mask):
        return torch.bincount(y[mask], minlength=10).tolist()
    def confusion(pred):
        return torch.bincount(10*y+pred, minlength=100).reshape(10,10).tolist()
    # Paired bootstrap uses the same resampled images for both decision rules.
    eye = torch.eye(10, device=y.device)
    comparison = paired(eye[final], eye[first], y)
    return dict(count=len(y), before=int((first == y).sum()), second=int((second == y).sum()),
                reachable=int(inside.sum()), correct=int((final == y).sum()),
                switches=int(changed.sum()), outside_switches=int((changed & ~inside).sum()),
                fixed_by_digit=counts(fixed), lost_by_digit=counts(lost),
                before_confusion=confusion(first), confusion=confusion(final), **comparison)


@torch.no_grad()
def score(out, archive, device):
    b.configure(device)
    record, models = verify(out, archive, device)
    chosen = models[record["selected"]]
    file = out/"chooser.pt"
    torch.save(chosen, file)
    original_results = b.read(cc.SOURCE/"results.json")
    if original_results["scores"] != b.digest(cc.SOURCE/"scores.npz"):
        raise ValueError("Original scores changed")
    with np.load(archive, allow_pickle=False) as data:
        images = torch.as_tensor(data["x_test"], device=device)
        y = torch.as_tensor(data["y_test"], dtype=torch.long, device=device)
    inputs = cc.extract(images, chosen["first"], device)
    with np.load(cc.SOURCE/"scores.npz", allow_pickle=False) as ref:
        prior = ref[f"{chosen['first']['seed']}_corners_geometric"]
        np.testing.assert_array_equal(np.argsort(-prior, axis=1, kind="stable")[:,:2],
                                      inputs.pair.cpu().numpy())
        np.testing.assert_array_equal(ref["truth"], y.cpu().numpy())
    summaries = []
    arrays = dict(truth=y.cpu().numpy(), pair=inputs.pair.cpu().numpy())
    for name, model in models.items():
        net = cc.restore(model, device)
        shape, evidence = net.contributions(inputs)
        if not torch.isfinite(shape+evidence).all():
            raise ValueError("Nonfinite margin")
        final = cc.decide(inputs.pair, shape+evidence)
        result = outcomes(inputs.pair, final, y)
        print(name, "correct",result["correct"], "fixed",result["fixed"], "lost",result["lost"],
              "outside switches",result["outside_switches"], flush=True)
        summaries.append(dict(file=name, correct=result["correct"], fixed=result["fixed"], lost=result["lost"]))
        if name == record["selected"]:
            metrics = result
            arrays.update(shape=shape.cpu().numpy(), evidence=evidence.cpu().numpy(), prediction=final.cpu().numpy())
    np.savez_compressed(out/"predictions.npz", **arrays)
    b.write(out/"results.json", dict(selected=record["selected"], selection=b.digest(out/"selection.json"),
             model=b.digest(file), predictions=b.digest(out/"predictions.npz"), runs=summaries, metrics=metrics))
    print("Selected", record["selected"], "change", metrics["change_pp"], "paired interval", metrics["interval"])


if __name__ == "__main__":
    args = training.arguments(__doc__)
    score(args.out, args.archive, args.device)
