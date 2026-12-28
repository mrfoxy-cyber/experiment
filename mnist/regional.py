"""Replace each global filter maximum with a 2 x 2 grid in mixed-size Spatial."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import benchmark as b
import mixed
import mixed_score
from backprop import relation_margin

SIGNALS = 20 * 4 + 8 + 7
PARAMS = 2730
KIND = "joint_regional"


def quadrants(maps):
    """N x C x 4, ordered top left, top right, bottom left, bottom right."""
    n, c, h, w = maps.shape
    if h % 2 or w % 2:
        # Keep the public inference API for odd maps, sharing the middle row/column.
        return F.adaptive_max_pool2d(maps, (2, 2)).flatten(2)
    return maps.reshape(n, c, 2, h // 2, 2, w // 2).amax((3, 5)).flatten(2)


class RegionalDigits(b.DigitNet):
    def __init__(self, rules):
        super().__init__(rules, width=7, grayscale=True)
        self.head = nn.Linear(SIGNALS, 10)

    def original(self, x):
        maps = self.filters(x[:, None])
        # Each bank has five filters with four maxima each and two unchanged rules.
        pooled = quadrants(maps).reshape(len(x), 4, 20)
        spatial = torch.stack([relation_margin(maps, r) for r in self.rules], 1)
        return torch.cat((pooled, spatial.reshape(len(x), 4, 2)), 2).flatten(1)


class Regional(b.Spatial):
    def __init__(self, rules):
        nn.Module.__init__(self)
        self.base = RegionalDigits(rules)
        self.hidden = b.Curves(SIGNALS)
        self.output = b.Curves(10)


def restore(path, device="cpu"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["kind"] != KIND:
        raise ValueError("Expected a regional checkpoint")
    net = Regional(state["rules"])
    net.load_state_dict(state["weights"])
    return net.to(device).eval(), state


def fit(out, seed, rules, train, valid, device):
    torch.manual_seed(seed)
    net = Regional(rules).to(device)
    groups = b.rates(net, "joint")
    opt = torch.optim.Adam([dict(params=m.parameters(), lr=rate) for m, rate in groups])
    if sum(p.numel() for group in opt.param_groups for p in group["params"]) != PARAMS:
        raise ValueError("Unexpected parameter count")
    rng = torch.Generator().manual_seed(seed)
    start = perf_counter()
    history, best = [], None
    for epoch in range(b.EPOCHS + 1):
        if epoch:
            net.train()
            factor = 1 if epoch <= 14 else .3 if epoch <= 18 else .1
            for group, (_, rate) in zip(opt.param_groups, groups, strict=True):
                group["lr"] = rate * factor
            order = torch.randperm(len(train[0]["y"]), generator=rng).to(device)
            for ids in order.split(b.BATCH):
                opt.zero_grad(set_to_none=True)
                mixed.objective(net, train, ids).backward()
                opt.step()
        metric, _ = mixed.measure(net, valid, None)
        history.append(metric)
        if best is None or mixed.rank(metric) > best[0]:
            best = mixed.rank(metric), epoch, {k: v.detach().cpu().clone()
                                                for k, v in net.state_dict().items()}
        print(seed, epoch, metric["correct28"], metric["correct56"], metric["both"],
              round(perf_counter() - start, 1), flush=True)
    elapsed = perf_counter() - start
    file = out / f"regional-{seed}.pt"
    with file.open("xb") as f:
        torch.save(dict(kind=KIND, seed=seed, epoch=best[1], rules=rules, weights=best[2],
                        input_sizes=[28, 56], pooling=[2, 2]), f)
    row = dict(seed=seed, epoch=best[1], params=PARAMS, history=history,
               validation=history[best[1]], seconds=round(elapsed, 3),
               file=file.name, sha256=b.digest(file))
    b.write(file.with_suffix(".json"), row)
    return row


def baseline(folder):
    source = folder / "mixed"
    selection, choice = mixed_score.lock(folder, source)
    plan = selection["plan"]
    if (plan["batch_pairs"] != b.BATCH or plan["epochs"]["scratch"] != b.EPOCHS
            or plan["sizes"] != [28, 56] or plan["objective_weights"] != [.5, .5]):
        raise ValueError("Mixed training settings changed")
    rows = [r for r in selection["runs"] if r["mode"] == "scratch"]
    if choice not in [r["file"] for r in rows]:
        raise ValueError("Expected mixed-size training from the start")
    return rows, choice


def train(folder, path, device, destination):
    b.configure(device)
    if b.digest(path) != b.CHECKSUM:
        raise ValueError("Archive changed")
    rows, _ = baseline(folder)
    out = folder / destination
    out.mkdir(exist_ok=False)
    plan = dict(epochs=b.EPOCHS, seeds=b.SEEDS, params=PARAMS, signals=SIGNALS,
                pooling=[2, 2], sizes=[28, 56], objective_weights=[.5, .5],
                batch_pairs=b.BATCH, code=b.digest(Path(__file__)), split_seed=b.SPLIT_SEED,
                archive=b.CHECKSUM, device=device, torch=str(torch.__version__),
                hardware=torch.cuda.get_device_name() if device=="cuda" else "CPU",
                baseline=b.digest(folder / "mixed/selection.json"),
                selection="total correct views, then both correct, then lowest mean validation loss")
    b.write(out / "plan.json", plan)
    with np.load(path, allow_pickle=False) as data:
        x, y = data["x_train"], data["y_train"]
    train_set, valid = [mixed.paired_inputs(x[i], y[i], device) for i in b.split()]
    runs = []
    for row in rows:
        _, state = b.restore(folder / "mixed" / row["file"], "cpu")
        runs.append(fit(out, row["seed"], state["rules"], train_set, valid, device))
    choice = max(runs, key=lambda r: mixed.rank(r["validation"]))["file"]
    b.write(out / "selection.json", dict(plan=plan, runs=runs, chosen_by_validation=choice))
    print("Selected on validation", choice)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path, default=b.ARCHIVE)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out", default="regional")
    args = parser.parse_args()
    train(args.folder, args.archive, args.device, args.out)
