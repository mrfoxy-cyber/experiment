"""Evaluate the frozen continuation models on MNIST, without digit labels."""
from pathlib import Path

import numpy as np
import torch

from chunk_train import arguments, b, cf


def load_selected(out, archive):
    plan = b.read(out/"plan.json")
    record = b.read(out/"selection.json")
    if (plan["archive"] != b.digest(archive) or plan["archive"] != b.CHECKSUM
            or plan["model_code"] != b.digest(Path(cf.__file__))
            or record["plan"] != b.digest(out/"plan.json")
            or record["single"] != b.digest(out/"single.pt")):
        raise ValueError("Changed data, model code or experiment files")
    models = []
    for row in record["models"]:
        seed = row["seed"]
        file = out/f"{seed}.pt"
        if row["sha256"] != b.digest(file):
            raise ValueError("Changed weights")
        model = torch.load(file, map_location="cpu", weights_only=True)
        choices = [(loss, run["sigma"], i+1) for run in record["runs"] if run["seed"] == seed
                   for i, loss in enumerate(run["validation_nll"])]
        if (min(choices) != (model["validation_nll"], model["sigma"], model["epoch"])
                or model["seed"] != seed or model["tables"].shape != (cf.NEURONS, 7, 13)
                or not torch.isfinite(model["tables"]).all()):
            raise ValueError("Model disagrees with selection history")
        models.append(model)
    best = min(models, key=lambda x: x["validation_nll"])
    if best["seed"] != record["selected"] or [m["seed"] for m in models] != plan["seeds"]:
        raise ValueError("Unexpected seed selection")
    baseline = torch.load(out/"single.pt", map_location="cpu", weights_only=True)
    return models, best, baseline


def evaluate(features, model, baseline):
    a, d, y = features
    predictions, logits = cf.apply_tables(a, d, model["tables"].to(a.device))
    prob = logits.softmax(-1)
    target = y[:, None, :]
    err = cf.integral_error(predictions, target)
    joint = cf.log_joint(logits, err, model["sigma"])
    flat = cf.log_joint(torch.zeros_like(logits), err, model["sigma"])
    average = (predictions * prob.unsqueeze(-1)).sum(1)
    x = torch.cat((a, d, torch.ones_like(d[:, :1])), 1).double()
    single = x @ baseline["weights"].to(a.device).T
    one = cf.integral_error(single, y)
    one_nll = -cf.log_joint(torch.zeros_like(one[:, None]), one[:, None], baseline["sigma"])[:, 0]
    errors = dict(copy=cf.integral_error(d.double(), y), single=one,
                  top=err.gather(1, prob.argmax(1, keepdim=True))[:, 0],
                  mixture=cf.integral_error(average, y), uniform=cf.integral_error(predictions.mean(1), y),
                  nearest=err.min(1).values)
    def summary(mask):
        return dict(count=int(mask.sum()), rmse={k: float(v[mask].mean().sqrt()) for k,v in errors.items()},
                    nll=float(-joint[mask].logsumexp(1).mean()),
                    uniform_nll=float(-flat[mask].logsumexp(1).mean()), single_nll=float(one_nll[mask].mean()))
    row = dict(seed=model["seed"], sigma=model["sigma"], epoch=model["epoch"],
               all=summary(torch.ones(len(y), dtype=torch.bool, device=y.device)),
               ink=summary(y.ne(0).any(1)), mass=prob.mean(0).tolist(),
               responsibility=joint.softmax(1).mean(0).tolist())
    # The report recomputes predictions in the browser. Keep reference cases for testing.
    refs = []
    for idx in (0, 3, 5, 6, 1267, len(y)-1):
        refs.append(dict(index=idx, prob=prob[idx].tolist(), prediction=predictions[idx].tolist(),
                         error=err[idx].tolist(), responsibility=joint[idx].softmax(0).tolist()))
    return row, refs


@torch.no_grad()
def score(out, archive, device):
    b.configure(device)
    models, best, baseline = load_selected(out, archive)
    with np.load(archive, allow_pickle=False) as data:
        images = torch.as_tensor(data["x_test"], device=device)
    features = cf.triples(cf.chunks(images))
    rows = []
    for model in models:
        row, refs = evaluate(features, model, baseline)
        rows.append(row)
        print(row["seed"], row["all"], flush=True)
        if model is best:
            checks = refs
    terms = ["1", "x", "y", "x^2", "xy", "y^2"]
    weights = dict(seed=best["seed"], sigma=best["sigma"], outputs=[*terms, "logit"],
                   inputs=[f"{name} {term}" for name in ("previous", "current") for term in terms]+["bias"],
                   tables=best["tables"].tolist())
    b.write(out/"weights.json", weights)
    b.write(out/"results.json", dict(rows=rows, selected=best["seed"], checks=checks,
                                     selection=b.digest(out/"selection.json"), weights=b.digest(out/"weights.json")))


if __name__ == "__main__":
    args = arguments(__doc__)
    score(args.out, args.archive, args.device)
