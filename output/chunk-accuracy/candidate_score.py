"""Replay the two source experiments, then compare top-four confirmation rules."""
from pathlib import Path

import numpy as np
import torch

import candidate_check as cc
from candidate_check import ca, b, u, UNKNOWN


def summarize(evidence, y):
    """Keep the original four-way comparison relative to its 99.9% baseline."""
    results = cc.decisions(evidence)
    held = results["original"] == UNKNOWN
    leader = evidence.candidates()[:,0]
    rows = {}
    for name, result in results.items():
        if name in ("two_view", "cascade", "agreement"):
            continue
        extra = held & (result != UNKNOWN)
        rows[name] = dict(**u.counts(result,y), added=int(extra.sum()),
                          added_wrong=int((extra & (result != y)).sum()),
                          fixed=int((extra & (leader != y) & (result == y)).sum()),
                          spoiled=int((extra & (leader == y) & (result != y)).sum()))
    return rows


def counts(decisions, y):
    """Exclude both kinds of abstention from coverage and answer accuracy."""
    totals = u.counts(decisions.masked_fill(decisions == cc.AMBIGUOUS, UNKNOWN), y)
    totals["ambiguous"] = int((decisions == cc.AMBIGUOUS).sum())
    totals["unknown"] -= totals["ambiguous"]
    return totals


def two_view_stages(strokes, final, y):
    best, first = strokes.max(1)
    direct, high, middle, low, held = cc.score_bands(best)
    switched = (final >= 0) & (final != first)
    return dict(direct=counts(final[direct],y[direct]), high=counts(final[high],y[high]),
                standard=counts(final[middle],y[middle]),
                strong=counts(final[low],y[low]), below_minimum=counts(final[held],y[held]),
                overall=counts(final,y),
                switched_ids=torch.where(switched)[0].tolist(),
                wrong_ids=torch.where((final >= 0) & (final != y))[0].tolist())


def stages(evidence, y):
    """Count first and second decisions separately, including conflicts."""
    first, best = u.decide(evidence.strokes, cc.CUTOFF)
    final = cc.decisions(evidence)["cascade"]
    sent = (first == UNKNOWN) & (best > .1)
    qualified = evidence.votes()[sent] >= cc.CUTOFF
    votes = qualified.sum(2)
    missing = (votes == 0).any(1) & (final[sent] == UNKNOWN)
    answered = sent & (final >= 0)
    changed = answered & (final != evidence.candidates()[:,0])
    return dict(cutoff=cc.CUTOFF, ambiguity_cutoff=cc.AMBIGUITY_CUTOFF,
                first=counts(first,y), forwarded=int(sent.sum()),
                second=counts(final[sent],y[sent]) if sent.any() else None,
                missing=int(missing.sum()),
                switched=int(changed.sum()), switched_correct=int((changed & (final==y)).sum()),
                overall=counts(final,y), wrong_ids=torch.where((final >= 0)&(final != y))[0].tolist())


def replay(evidence, y):
    for folder in (ca.HERE/"unknown", cc.SPECIALISTS):
        source = b.read(folder/"results.json")
        key = "predictions_hash" if folder == cc.SPECIALISTS else "predictions"
        if source[key] != b.digest(folder/"predictions.npz"):
            raise ValueError(f"Changed predictions in {folder}")
        with np.load(folder/"predictions.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(y.numpy(), data["truth"])
            if folder == cc.SPECIALISTS:
                prev = torch.from_numpy(data["independent"]).transpose(0,1).double().sigmoid()
                torch.testing.assert_close(evidence.detectors, prev, atol=2e-5, rtol=1e-5)
                torch.testing.assert_close(evidence.detectors >= .5, prev >= .5)
            else:
                np.testing.assert_allclose(evidence.strokes.numpy(),data["probabilities"],atol=2e-5)
                np.testing.assert_array_equal(cc.decisions(evidence)["original"].numpy(),data["decision"])


def run(out, archive, device):
    b.configure(device)
    if b.digest(archive) != b.CHECKSUM:
        raise ValueError("Changed MNIST archive")
    model = cc.load(device)
    def read(split):
        with np.load(archive, allow_pickle=False) as data:
            if split == "validation":
                index = b.split()[1]
                images, labels = data["x_train"][index],data["y_train"][index]
            else:
                images, labels = data["x_test"],data["y_test"]
        ev = cc.inspect(model,images)
        return cc.Evidence(*(x.cpu() for x in ev)),torch.as_tensor(labels).long()

    ev, y = read("validation")
    val = summarize(ev,y)
    # Store all settings and validation results before reading the official test rows.
    out.mkdir(parents=True,exist_ok=False)
    b.write(out/"validation.json",dict(archive=b.CHECKSUM,split=b.SPLIT_SEED,
            sources=[b.digest(folder/"selection.json") for folder in (u.SOURCE,cc.SPECIALISTS)],
            code=[b.digest(Path(p)) for p in (cc.__file__,u.__file__,__file__)],
            top=cc.TOP, base=u.DEFAULT, minimum=cc.MIN_STROKE, selected="confirmed", rows=val))
    print("Validation",val,flush=True)
    ev, y = read("test")
    replay(ev,y)
    rows = summarize(ev,y)
    choices = cc.decisions(ev)
    digits = ev.candidates()
    ranks = (digits == y[:,None]).sum(0).tolist()
    with (out/"predictions.npz").open("xb") as file:
        np.savez_compressed(file,truth=y.numpy(),strokes=ev.strokes.numpy(),
                            detectors=ev.detectors.numpy(),candidates=digits.numpy(),
                            **{k:v.numpy() for k,v in choices.items()})
    b.write(out/"results.json", dict(rows=rows, ranks=ranks, selected="confirmed",
                                    validation=b.digest(out/"validation.json"),
                                    predictions=b.digest(out/"predictions.npz")))
    print("Test",rows,flush=True)


if __name__ == "__main__":
    args = ca.arguments()
    run(args.out,args.archive,args.device)
