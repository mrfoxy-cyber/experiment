"""Train two-input function predictors on MNIST without using digit labels."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

import benchmark as b
import chunk_functions as cf

BATCH = 4096
EPOCHS = 30
SCALES = (.055, .070, .085)


def prepare(features, mapping):
    """Use one change of basis for all splits, with training-only scale factors."""
    a, d, target = features
    both = torch.cat((a, d), -1).double() @ mapping[:-1, :-1].to(a.device).T
    return torch.cat((both, target.double() @ cf.L.to(a.device)), 1).float()


def input_map(train):
    # Row-vector functions c -> c L, standardized per input for conditioning.
    block = torch.block_diag(cf.L, cf.L)
    x = torch.cat(train[:2], 1).double() @ block.to(train[0].device)
    scale = x.std(0).cpu().clamp_min(1e-6)
    return torch.block_diag((block / scale).T, torch.ones(1, 1, dtype=block.dtype))


def single(train):
    """Least squares solution for one two-input affine function predictor."""
    a, d, y = train
    x = torch.cat((a, d, torch.ones_like(d[:, :1])), 1).double()
    w = torch.linalg.solve(x.T @ x, x.T @ y.double())
    error = cf.integral_error(x @ w, y)
    return dict(weights=w.T.cpu().contiguous(), sigma=float((error.mean()/cf.TERMS).sqrt()))


def loss(net, batch, sigma):
    previous, current, target = batch.split(cf.TERMS, dim=1)
    predictions, logits = net(previous, current)
    errors = (predictions - target[:, None, :]).square().sum(-1)
    return -cf.log_joint(logits, errors, sigma).logsumexp(-1).mean()


def train_one(train, valid, mapping, seed, sigma):
    torch.manual_seed(seed)
    net = cf.Predictors().to(train.device)
    opt = torch.optim.Adam(net.parameters(), lr=.006)
    gen = torch.Generator(device=train.device).manual_seed(seed)
    history, best = [], math.inf
    for epoch in range(1, EPOCHS+1):
        t = (epoch-1) / (EPOCHS-1)
        opt.param_groups[0]["lr"] = .0003 + .0057 * (.5 + .5 * math.cos(math.pi*t))
        order = torch.randperm(len(train), generator=gen, device=train.device)
        for ids in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            nll = loss(net, train.index_select(0, ids), sigma)
            nll.backward()
            opt.step()
        with torch.no_grad():
            score = float(loss(net, valid, sigma))
            if not math.isfinite(score):
                raise ValueError("Nonfinite validation loss")
            history.append(score)
            if score < best:
                best = score
                state = dict(seed=seed, sigma=sigma, epoch=epoch, validation_nll=score,
                             tables=net.export(mapping))
    print(seed, sigma, "epoch", state["epoch"], "validation NLL", round(best, 5), flush=True)
    return state, history


def fit(out, archive, device):
    if b.digest(archive) != b.CHECKSUM:
        raise ValueError("Different MNIST archive")
    b.configure(device)
    out.mkdir(parents=True, exist_ok=False)
    with np.load(archive, allow_pickle=False) as data:
        raw = torch.as_tensor(data["x_train"], device=device)
    functions = cf.chunks(raw)
    train, valid = [cf.triples(functions[torch.as_tensor(i, device=device)]) for i in b.split()]
    mapping = input_map(train)
    tr, va = prepare(train, mapping), prepare(valid, mapping)
    plan = dict(archive=b.CHECKSUM, split_seed=b.SPLIT_SEED, seeds=b.SEEDS, scales=SCALES,
                epochs=EPOCHS, batch=BATCH, neurons=cf.NEURONS, train=len(tr), validation=len(va),
                model_code=b.digest(Path(cf.__file__)), train_code=b.digest(Path(__file__)))
    b.write(out / "plan.json", plan)
    baseline = single(train)
    torch.save(baseline, out / "single.pt")
    runs, choices = [], []
    for seed in b.SEEDS:
        trials = []
        for sigma in SCALES:
            model, history = train_one(tr, va, mapping, seed, sigma)
            trials.append(model)
            runs.append(dict(seed=seed, sigma=sigma, validation_nll=history))
        winner = min(trials, key=lambda x: x["validation_nll"])
        # Replay the ordinary coefficient tables before keeping the checkpoint.
        pred, z = cf.apply_tables(*valid[:2], winner["tables"].to(device))
        err = cf.integral_error(pred, valid[-1][:, None])
        nll = float(-cf.log_joint(z, err, winner["sigma"]).logsumexp(1).mean())
        if abs(nll - winner["validation_nll"]) > 1e-4:
            raise ValueError("Exported predictor does not replay validation")
        file = out / f"{seed}.pt"
        torch.save(winner, file)
        choices.append(dict(seed=seed, sigma=winner["sigma"], epoch=winner["epoch"],
                            validation_nll=winner["validation_nll"], sha256=b.digest(file)))
    selected = min(choices, key=lambda x: x["validation_nll"])["seed"]
    b.write(out / "selection.json", dict(plan=b.digest(out/"plan.json"), runs=runs,
                                       models=choices, selected=selected, single=b.digest(out/"single.pt")))
    return selected


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("out", type=Path)
    parser.add_argument("--archive", type=Path, default=b.ARCHIVE)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments(__doc__)
    print("Selected", fit(args.out, args.archive, args.device))
