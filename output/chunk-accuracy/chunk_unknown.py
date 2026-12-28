"""Use the three frozen stroke classifiers to return a digit or Unknown."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

import chunk_accuracy as ca
from chunk_accuracy import b

SOURCE = ca.HERE / "run"
UNKNOWN = -1
DEFAULT = .999
CUTOFFS = (0., .99, .999, .9999, .99999)


class Readers(nn.Module):
    """Share one measurement of each image across the three dense networks."""
    def __init__(self, models):
        super().__init__()
        self.measure = models[0][0]
        self.heads = nn.ModuleList(model[1] for model in models)

    def forward(self, x):
        features = self.measure(x)
        votes = torch.stack([head(features).double().softmax(-1) for head in self.heads])
        return votes.mean(0)


def load(device="cpu", source=SOURCE):
    record = b.read(source/"selection.json")
    runs = [r for r in record["runs"] if r["method"] == "strokes"]
    if ([r["seed"] for r in runs] != list(b.SEEDS) or
            record["plan"] != b.digest(source/"plan.json") or
            b.read(source/"plan.json") != ca.plan()):
        raise ValueError("Expected the original three stroke models")
    models = []
    for r in runs:
        file = source/r["file"]
        if b.digest(file) != r["sha256"]:
            raise ValueError(f"Changed stroke checkpoint {file}")
        models.append(ca.restore(file, device))
    return Readers(models).eval()


def decide(probabilities, cutoff=DEFAULT):
    """An exact cutoff match is accepted. Scores use fractions in [0,1]."""
    if not 0 <= cutoff <= 1:
        raise ValueError("Use a cutoff between 0 and 1")
    if (probabilities.ndim != 2 or probabilities.shape[1] != 10 or
            not torch.isfinite(probabilities).all() or (probabilities < 0).any() or
            (probabilities > 1).any() or not torch.allclose(
                probabilities.sum(1), torch.ones_like(probabilities[:,0]))):
        raise ValueError("Expected ten probabilities per image")
    best, digit = probabilities.max(dim=1)
    return digit.masked_fill(best < cutoff, UNKNOWN), best


@torch.inference_mode()
def scores(model, images):
    x = torch.as_tensor(images, device=next(model.parameters()).device)
    if x.dtype != torch.uint8 or x.ndim != 3 or x.shape[1:] != (28,28) or not len(x):
        raise ValueError("Expected a nonempty batch of 28 x 28 byte images")
    probabilities = ca.logits(model, x.float()/255)
    # A constant frame has no stroke information.
    flat = x.flatten(1)
    probabilities[flat.amax(1) == flat.amin(1)] = .1
    return probabilities


def predict(model, images, cutoff=DEFAULT):
    """Return labels (-1 for Unknown) and the winning mean softmax scores."""
    return decide(scores(model, images), cutoff)


def labels(digits):
    return ["Unknown" if n == UNKNOWN else str(n) for n in digits.tolist()]


def counts(decisions, y):
    answered = decisions != UNKNOWN
    accepted = int(answered.sum())
    right = int(((decisions == y) & answered).sum())
    return dict(correct=right, wrong=accepted-right, unknown=len(y)-accepted,
                answered=accepted, coverage=100*accepted/len(y),
                accuracy=100*right/accepted if accepted else None)


def summarize(probs, y):
    return [dict(cutoff=c, **counts(decide(probs, c)[0], y)) for c in CUTOFFS]


def validate(model, archive):
    if b.digest(archive) != b.CHECKSUM:
        raise ValueError("Changed MNIST archive")
    with np.load(archive, allow_pickle=False) as data:
        ids = b.split()[1]
        images = data["x_train"][ids]
        truth = torch.from_numpy(data["y_train"][ids]).long()
    probs = scores(model, images).cpu()
    guesses, best = decide(probs, 0)
    wrong = best[guesses != truth]
    return dict(archive=b.CHECKSUM, selection=b.digest(SOURCE/"selection.json"),
                code=b.digest(Path(__file__)), seeds=list(b.SEEDS),
                maximum_wrong_score=float(wrong.max()) if len(wrong) else None,
                default=DEFAULT, unknown=UNKNOWN, rows=summarize(probs, truth))


def run(out, archive, device):
    b.configure(device)
    model = load(device)
    # Freeze all operating points and their validation results before opening test arrays.
    validation = validate(model, archive)
    out.mkdir(parents=True, exist_ok=False)
    b.write(out/"validation.json", validation)
    print("Validation", validation, flush=True)
    with np.load(archive, allow_pickle=False) as data:
        images = data["x_test"]
        truth = torch.from_numpy(data["y_test"]).long()
    probs = scores(model, images).cpu()
    guesses, best = decide(probs, 0)
    decisions, _ = decide(probs)
    previous = b.read(SOURCE/"results.json")
    if b.digest(SOURCE/"predictions.npz") != previous["predictions"]:
        raise ValueError("Changed reference predictions")
    selected = previous["methods"]["strokes"]["selected"]
    seed_index = [f"strokes-{s}.pt" for s in b.SEEDS].index(selected)
    with np.load(SOURCE/"predictions.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["truth"], truth.numpy())
        old = torch.from_numpy(data["strokes"][seed_index]).long()
    old_error = old != truth
    results = dict(validation=b.digest(out/"validation.json"), default=DEFAULT,
                   rows=summarize(probs, truth), previous=selected,
                   prior_errors=int(old_error.sum()),
                   prior_fixed=int((old_error & (decisions == truth)).sum()),
                   prior_deferred=int((old_error & (decisions == UNKNOWN)).sum()),
                   prior_still_wrong=int((old_error & (decisions != truth) & (decisions != UNKNOWN)).sum()),
                   new_wrong=int((~old_error & (decisions != truth) & (decisions != UNKNOWN)).sum()))
    with (out/"predictions.npz").open("xb") as file:
        np.savez_compressed(file, truth=truth.numpy(), previous=old.numpy(),
                            probabilities=probs.numpy(), guess=guesses.numpy(),
                            score=best.numpy(), decision=decisions.numpy())
    results["predictions"] = b.digest(out/"predictions.npz")
    b.write(out/"results.json", results)
    print("Test", results)


if __name__ == "__main__":
    args = ca.arguments()
    run(args.out, args.archive, args.device)
