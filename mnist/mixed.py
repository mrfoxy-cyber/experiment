"""Fit one unchanged learned-curve model to paired 28 and 56 pixel MNIST images."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import benchmark as b
import native
from relearn import enlarged, EXTRA
from score_mnist import verify_selection

SCHEDULES = {"continue": EXTRA, "scratch": b.EPOCHS}


def paired_inputs(x, y, device):
    return native.inputs(x, y, device), enlarged(x, y, device)


def architecture(net):
    count = sum(p.numel() for p in net.parameters())
    if (count != 1890 or net.base.head.in_features != 35 or net.base.head.out_features != 10
            or not all(p.requires_grad for p in net.parameters())):
        raise ValueError("The learned-curve architecture changed")
    return count


def counts(y, small, big):
    a, z = small == y, big == y
    return dict(correct28=int(a.sum()), correct56=int(z.sum()), both=int((a & z).sum()),
                only28=int((a & ~z).sum()), only56=int((~a & z).sum()), neither=int((~a & ~z).sum()))


def measure(net, pair, ref):
    stats, preds = zip(*(b.evaluate(net, "joint", d, ref) for d in pair))
    result = counts(pair[0]["y"], *preds)
    result["mean_loss"] = sum(m["loss"] for m in stats)/2
    return result, [p.cpu().numpy().astype("uint8") for p in preds]


def rank(result):
    return (result["correct28"]+result["correct56"], result["both"], -result["mean_loss"])


def objective(net, pair, ids):
    # Both terms are evaluated on the same weights and the same underlying digits.
    small, big = pair
    y = small["y"][ids]
    a = F.cross_entropy(b.forward(net, "joint", small, ids), y)
    z = F.cross_entropy(b.forward(net, "joint", big, ids), y)
    curves = list(net.hidden.parameters())+list(net.output.parameters())
    return .5*(a+z) + b.PENALTY*torch.cat(curves).square().mean()


def train_one(folder, out, mode, row, train, valid, device):
    seed = row["seed"]
    parent, state = b.restore(folder / row["file"], device)
    if state["seed"] != seed or state["kind"] != "joint" or b.digest(folder / row["file"]) != row["sha256"]:
        raise ValueError("Wrong 28-pixel parent")
    torch.manual_seed(seed)
    net = parent if mode == "continue" else b.build("joint", state["rules"]).to(device)
    params = architecture(net)
    if net.state_dict().keys() != parent.state_dict().keys():
        raise ValueError("Wrong model layout")
    ref = state["targets"].to(device)
    groups = b.rates(net, "joint")
    opt = torch.optim.Adam([dict(params=m.parameters(), lr=rate) for m,rate in groups])
    rng = torch.Generator().manual_seed(seed)
    history, best = [], None
    start = perf_counter()
    for epoch in range(SCHEDULES[mode]+1):
        if epoch:
            net.train()
            factor = .3 if mode=="continue" else (1 if epoch<=14 else .3 if epoch<=18 else .1)
            for group, (_, rate) in zip(opt.param_groups, groups, strict=True):
                group["lr"] = rate*factor
            order = torch.randperm(len(train[0]["y"]), generator=rng).to(device)
            for ids in order.split(b.BATCH):
                opt.zero_grad(set_to_none=True)
                objective(net, train, ids).backward()
                opt.step()
        metric, _ = measure(net, valid, ref)
        if epoch == 0 and mode == "continue" and metric["correct28"] != row["validation"]["correct"]:
            raise ValueError("Original validation accuracy did not replay")
        history.append(metric)
        if best is None or rank(metric) > best[0]:
            best = rank(metric), epoch, {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        print(mode, seed, epoch, metric["correct28"], metric["correct56"], metric["both"],
              round(perf_counter()-start,1), flush=True)
    file = out / f"{mode}-{seed}.pt"
    parent_hash = row["sha256"] if mode == "continue" else None
    with file.open("xb") as f:
        torch.save(dict(kind="joint", seed=seed, epoch=best[1], rules=state["rules"],
                        weights=best[2], targets=state["targets"], input_sizes=[28,56],
                        mode=mode, parent=parent_hash), f)
    result = dict(mode=mode, seed=seed, params=params, epoch=best[1], parent=parent_hash,
                  history=history, validation=history[best[1]], seconds=round(perf_counter()-start,3),
                  file=file.name, sha256=b.digest(file))
    b.write(file.with_suffix(".json"), result)
    return result


def train(folder, path, device, destination):
    b.configure(device)
    if b.digest(path) != b.CHECKSUM:
        raise ValueError("Archive changed")
    log = verify_selection(folder)
    parents = [r for r in log["runs"] if r["kind"]=="joint_28"]
    out = folder / destination
    out.mkdir(exist_ok=False)
    plan = dict(epochs=SCHEDULES, seeds=b.SEEDS, params=1890, signals=35, sizes=[28,56],
                objective_weights=[.5,.5], batch_pairs=b.BATCH, code=b.digest(Path(__file__)),
                split_seed=b.SPLIT_SEED, archive=b.CHECKSUM, device=device, torch=str(torch.__version__),
                hardware=torch.cuda.get_device_name() if device=="cuda" else "CPU",
                selection="total correct views, then both correct, then lowest mean validation loss")
    b.write(out / "plan.json", plan)
    with np.load(path, allow_pickle=False) as data:
        x, y = data["x_train"], data["y_train"]
    train_set, valid = [paired_inputs(x[i], y[i], device) for i in b.split()]
    rows = []
    for mode in SCHEDULES:
        for row in parents:
            rows.append(train_one(folder, out, mode, row, train_set, valid, device))
    b.write(out / "selection.json", dict(plan=plan, runs=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path, default=b.ARCHIVE)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out", default="mixed")
    args = parser.parse_args()
    train(args.folder, args.archive, args.device, args.out)

