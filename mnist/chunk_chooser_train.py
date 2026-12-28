"""Train the second stage using only the original MNIST training archive."""
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import chunk_chooser as cc
import generalization as gen
from chunk_digits import b, training

EPOCHS, BATCH, VIEWS = 36, 512, 6
VIEW_SEED = 381
METHODS = ("original", "varied")


def recipe():
    return dict(first=b.digest(cc.SOURCE/"corners.pt"), archive=b.CHECKSUM,
                split=b.SPLIT_SEED, methods=list(METHODS), seeds=list(b.SEEDS),
                views=VIEWS, view_seed=VIEW_SEED, epochs=EPOCHS, batch=BATCH,
                code=[b.digest(Path(p)) for p in (__file__, cc.__file__, cc.dirs.__file__,
                                                 cc.cf.__file__, gen.__file__)])


def read_split(archive, device):
    if b.digest(archive) != b.CHECKSUM:
        raise ValueError("Different MNIST archive")
    with np.load(archive, allow_pickle=False) as data:
        raw = torch.as_tensor(data["x_train"], device=device)
        labels = torch.as_tensor(data["y_train"], dtype=torch.long, device=device)
    return [(raw[i], labels[i]) for i in b.split()]


def view(x, rng):
    """Small position, slant and rotation variations on training images only."""
    a,d,r,s = torch.rand(4, len(x), generator=rng, device=x.device)*2-1
    z = gen.transform(x.flatten(1).float()/255, a*1.25, d*1.25, r*10, s*.16)
    return (z*255).round().byte().view_as(x)


def rank(row):
    return row["correct"], -row["loss"], -row["epoch"]


def choose(runs):
    return max(runs, key=lambda r: rank(r["selected"]))["file"]


@torch.no_grad()
def validate(net, valid, labels, epoch):
    net.eval()
    margin = net(valid)
    guesses = cc.decide(valid.pair, margin)
    inside = (valid.pair == labels[:,None]).any(1)
    target = (valid.pair[inside,0] == labels[inside]).float()
    loss = float(F.binary_cross_entropy_with_logits(margin[inside], target))
    if not math.isfinite(loss):
        raise ValueError("Nonfinite validation loss")
    return dict(epoch=epoch, correct=int((guesses == labels).sum()), loss=loss)


def fit_one(train_sets, valid, labels, method, seed):
    torch.manual_seed(seed)
    device = labels.device
    rng = torch.Generator(device=device).manual_seed(seed)
    net = cc.Chooser().to(device)
    net.normalize_from(train_sets[0][0].shape)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    best, history = None, []
    for epoch in range(1, EPOCHS+1):
        inputs, y = train_sets[0]
        if method == "varied":
            more, target = train_sets[1+(epoch-1)%VIEWS]
            inputs = cc.Inputs(*(torch.cat(p) for p in zip(inputs, more, strict=True)))
            y = torch.cat((y, target))
        scale = .5+.5*math.cos(math.pi*(epoch-1)/(EPOCHS-1))
        opt.param_groups[0]["lr"] = .00015+.00285*scale
        net.train()
        order = torch.randperm(len(y), generator=rng, device=device)
        for ids in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            margin = net(inputs.take(ids))
            # The runner-up is the positive class for this loss.
            loss = F.binary_cross_entropy_with_logits(-margin, y[ids].float())
            loss.backward()
            opt.step()
        row = validate(net, valid, labels, epoch)
        history.append(row)
        if best is None or rank(row) > rank(best):
            best = row
            saved = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    return saved, best, history


def fit(out, archive, device):
    b.configure(device)
    first = cc.original()
    (x,y), (vx,vy) = read_split(archive, device)
    out.mkdir(parents=True, exist_ok=False)
    b.write(out/"plan.json", recipe())
    valid = cc.extract(vx, first, device)
    valid_counts = (valid.pair == vy[:,None]).sum(0).tolist()
    print("Validation first and second", valid_counts, flush=True)
    rng = torch.Generator(device=device).manual_seed(VIEW_SEED)
    sets, counts, runs = [], [], []
    for i in range(VIEWS+1):
        images = x if i == 0 else view(x, rng)
        inputs = cc.extract(images, first, device)
        sets.append(cc.trainable(inputs, y))
        counts.append((inputs.pair == y[:,None]).sum(0).tolist())
        print("Training view", i, "first and second", counts[-1], flush=True)
    for method in METHODS:
        for seed in b.SEEDS:
            state, best, history = fit_one(sets, valid, vy, method, seed)
            file = out/f"{method}-{seed}.pt"
            torch.save(state, file)
            runs.append(dict(method=method, seed=seed, selected=best, history=history,
                             file=file.name, sha256=b.digest(file)))
            print(method, seed, best, flush=True)
            b.write(out/f"{method}-{seed}.json", runs[-1])
    selected = choose(runs)
    b.write(out/"selection.json", dict(plan=b.digest(out/"plan.json"), runs=runs, selected=selected,
                                       train_counts=counts, validation_counts=valid_counts))
    print("Selected", selected, flush=True)


if __name__ == "__main__":
    args = training.arguments(__doc__)
    fit(args.out, args.archive, args.device)
