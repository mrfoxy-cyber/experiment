"""Exploratory follow-up. Adapt the three native joint checkpoints to doubled digits."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import benchmark as b
import native
from score_mnist import paired, verify_selection

EXTRA = 5


def enlarged(x, y, device):
    big = F.interpolate(native.frame(x)[:, None], scale_factor=2, mode="bilinear",
                        align_corners=False)[:, 0]
    return native.inputs(big, y, device)


def adapt(folder, out, row, train, valid, device):
    seed = row["seed"]
    net, state = b.restore(folder / row["file"], device)
    if state["kind"] != "joint" or state["seed"] != seed:
        raise ValueError("Wrong parent model")
    ref = state["targets"].to(device)
    blocks = b.rates(net, "joint")
    opt = torch.optim.Adam([dict(params=m.parameters(), lr=rate*.3) for m, rate in blocks])
    rng = torch.Generator().manual_seed(seed)
    curves = list(net.hidden.parameters())+list(net.output.parameters())
    begin = perf_counter()
    history, best = [], None
    for epoch in range(EXTRA+1):
        if epoch:
            net.train()
            ids = torch.randperm(len(train["y"]), generator=rng).to(device)
            for batch in ids.split(b.BATCH):
                z = b.forward(net, "joint", train, batch)
                loss = F.cross_entropy(z, train["y"][batch]) + b.PENALTY*torch.cat(curves).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        metric, _ = b.evaluate(net, "joint", valid, ref)
        rank = (metric["correct"], -metric["loss"])
        history.append(metric)
        if best is None or rank > best[0]:
            best = rank, epoch, {k: v.detach().cpu().clone() for k,v in net.state_dict().items()}
        print(seed, epoch, metric["correct"], round(perf_counter()-begin, 2), flush=True)
    file = out / f"joint-{seed}.pt"
    state.update(epoch=best[1], weights=best[2], input_size=56, parent=row["sha256"],
                 parent_epoch=row["epoch"])
    with file.open("xb") as f:
        torch.save(state, f)
    return dict(seed=seed, epoch=best[1], seconds=round(perf_counter()-begin,3), history=history,
                sha256=b.digest(file), parent=row["sha256"], file=file.name)


def run(folder, path, device):
    b.configure(device)
    if b.digest(path) != b.CHECKSUM:
        raise ValueError("Wrong MNIST archive")
    log = verify_selection(folder)
    rows = [r for r in log["runs"] if r["kind"] == "joint_28"]
    out = folder / "relearn56"
    out.mkdir(exist_ok=False)
    b.write(out / "plan.json", dict(epochs=EXTRA, seeds=b.SEEDS, parent="joint_28",
                                    batch=b.BATCH, rate_multiplier=.3, source=b.digest(Path(__file__))))
    with np.load(path, allow_pickle=False) as archive:
        x, y = archive["x_train"], archive["y_train"]
    train, valid = [enlarged(x[i], y[i], device) for i in b.split()]
    selected = [adapt(folder, out, row, train, valid, device) for row in rows]
    b.write(out / "selection.json", selected)
    del train, valid
    with np.load(path, allow_pickle=False) as archive:
        x, y = archive["x_test"], archive["y_test"]
    small = native.inputs(x, y, device)
    big = enlarged(x, y, device)
    with np.load(folder / "larger_frames.npz", allow_pickle=False) as first:
        original = first["joint_28_enlarged56"]
    outputs = {"native28": [], "enlarged56": []}
    for i, row in enumerate(selected):
        if b.digest(out / row["file"]) != row["sha256"]:
            raise ValueError("Checkpoint changed")
        net, state = b.restore(out / row["file"], device)
        for key, data in [("native28",small), ("enlarged56",big)]:
            stats, p = b.evaluate(net, "joint", data, state["targets"].to(device))
            row[key] = stats["correct"]
            outputs[key].append(p.cpu().numpy().astype("uint8"))
        row.update(paired(y, original[i], outputs["enlarged56"][-1]))
        print(row["seed"], row["epoch"], row["native28"], row["enlarged56"], flush=True)
    with (out / "predictions.npz").open("xb") as f:
        np.savez_compressed(f, truth=y, **outputs)
    b.write(out / "results.json", selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path, default=b.ARCHIVE)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    run(args.folder, args.archive, args.device)

