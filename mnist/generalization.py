"""Teach the selected spatial gates to recognize a digit across small changes of pose."""
import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import depth_growth as d
from depth_growth import b, g, p

SOURCE = Path("run/depth-growth")
METHODS = ("original", "refit", "augmented", "consistent")
EPOCHS, BATCH = 12, 2048
CLEAN_BUDGET = 25  # validation digits out of 10,000
# dx and dy are pixels, positive right and down. Angles are clockwise.
VIEWS = {
    "clean": (0, 0, 0), "left": (-1, 0, 0), "right": (1, 0, 0),
    "up": (0, -1, 0), "down": (0, 1, 0), "ccw": (0, 0, -8), "cw": (0, 0, 8),
}


def transform(x, dx, dy, angle, shear=0):
    """Warp flattened images about the center. Outside the frame is blank ink."""
    dx, dy, angle, shear = (torch.as_tensor(v, device=x.device, dtype=x.dtype).expand(len(x))
                            for v in (dx, dy, angle, shear))
    r = angle * (math.pi / 180)
    c, s = r.cos(), r.sin()
    # Inverse grid sampling. One pixel is 2/28 in align_corners=False coordinates.
    a, h = c + shear*s, s - shear*c
    theta = torch.stack((a, h, -(a*dx+h*dy)/14, -s, c, (s*dx-c*dy)/14), 1)
    images = x.reshape(-1, 1, 28, 28)
    grid = F.affine_grid(theta.view(-1, 2, 3), images.shape, align_corners=False)
    warped = F.grid_sample(images, grid, padding_mode="zeros", align_corners=False)
    return (warped.flatten(1)*255).round().clamp(0, 255)/255


def augment(x, rng):
    noise = torch.rand(3, len(x), device=x.device, generator=rng)
    dx, dy, degrees = noise.unbind()
    return transform(x, (dx*3).floor()-1, (dy*3).floor()-1, 16*degrees-8)


def objective(logits, y, method):
    if method == "refit":
        return F.cross_entropy(logits, y)
    loss = F.cross_entropy(logits, y.repeat(2))
    if method == "augmented":
        return loss
    if method != "consistent":
        raise ValueError("Unknown training method")
    # Jensen-Shannon divergence keeps the two distributions close, even on hard digits.
    left, right = logits.log_softmax(1).chunk(2)
    middle = torch.logaddexp(left, right) - math.log(2)
    js = (left.exp()*(left-middle) + right.exp()*(right-middle)).sum(1).mean()/2
    return loss + 2*js


class Circuit:
    """Cache the frozen spatial responses that actually feed gates."""
    def __init__(self, model, device):
        self.layers = model["layers"]
        logic = model["logic"]
        self.graph = g.wiring(logic["edges"], logic["pairs"], device, require_parent=True)
        self.initial = logic["tables"].to(device)
        slots = sorted({i for edge in logic["edges"] for i in edge if i < g.PIXELS})
        keys = d.outputs(self.layers)
        self.keys = [keys[i] for i in slots]
        self.slots = torch.tensor(slots, device=device)

    def encode(self, x):
        signals = d.extract(x, self.layers, self.keys)
        return x.new_zeros(len(x), g.PIXELS).index_copy_(1, self.slots, signals)

    def predict(self, features, weights):
        return g.bank(features, weights, self.graph)[0].argmax(1)


def validation(circuit, features, y, weights, epoch):
    hits = torch.stack([circuit.predict(f, weights) == y for f in features])
    return dict(epoch=epoch, clean=int(hits[0].sum()), all_views=int(hits.all(0).sum()),
                total=int(hits.sum()))


def rank(row):
    return row["all_views"], row["clean"], row["total"], -row["epoch"]


def best(history):
    floor = history[0]["clean"] - CLEAN_BUDGET
    return max((row for row in history if row["clean"] >= floor), key=rank)


def choose(runs):
    # A single training recipe across seeds, chosen before opening the test set.
    def key(method):
        return tuple(sum(rank(run["selected"][method])[i] for run in runs) for i in range(4))
    return max(METHODS, key=key)


def recipe(source):
    selection = b.read(source/"selection.json")
    results = b.read(source/"results.json")
    if (selection["chosen"] != results["chosen"] or
            results["selection"] != b.digest(source/"selection.json") or
            selection["plan"]["archive"] != b.CHECKSUM or
            selection["plan"]["split_seed"] != b.SPLIT_SEED or
            [r["seed"] for r in results["files"]] != list(b.SEEDS)):
        raise ValueError("Expected the locked validation-selected depth run")
    return dict(code=b.digest(Path(__file__)), source=b.digest(source/"results.json"),
                depth=selection["chosen"], models=results["files"], methods=list(METHODS),
                archive=b.CHECKSUM, split_seed=b.SPLIT_SEED, epochs=EPOCHS, batch=BATCH,
                views=list(VIEWS), clean_budget=CLEAN_BUDGET)


def load_model(folder, info):
    path = folder/info["file"]
    if b.digest(path) != info["sha256"]:
        raise ValueError("Checkpoint changed")
    model = torch.load(path, weights_only=True, map_location="cpu")
    if model["logic"]["seed"] != info["seed"]:
        raise ValueError("Seed mismatch")
    return model


def fit(out, model, tr, va):
    seed = model["logic"]["seed"]
    x, y = tr
    vx, vy = va
    net = Circuit(model, x.device)
    order_rng = torch.Generator(device=x.device).manual_seed(seed)
    view_rng = torch.Generator(device=x.device).manual_seed(seed+10000)
    clean = net.encode(x)
    valid = [net.encode(vx if name == "clean" else transform(vx, *args))
             for name, args in VIEWS.items()]
    base = validation(net, valid, vy, net.initial, 0)
    print(seed, "original", base, flush=True)
    history = {m: [base] for m in METHODS}
    saved = {m: net.initial for m in METHODS}
    trainable = {m: net.initial.clone().requires_grad_() for m in METHODS[1:]}
    optimizers = {m: torch.optim.Adam([w], lr=.02) for m, w in trainable.items()}
    for epoch in range(1, EPOCHS+1):
        changed = net.encode(augment(x, view_rng))
        for ids in torch.randperm(len(x), device=x.device, generator=order_rng).split(BATCH):
            block = clean[ids]
            both = torch.cat((block, changed[ids]))
            for method, weights in trainable.items():
                opt = optimizers[method]
                opt.param_groups[0]["lr"] = .02 if epoch <= 8 else .005
                opt.zero_grad(set_to_none=True)
                features = block if method == "refit" else both
                logits = g.forward(features, weights, net.graph)[0]
                objective(logits, y[ids], method).backward()
                opt.step()
                with torch.no_grad():
                    weights.clamp_(0, 1)
        for method, weights in trainable.items():
            row = validation(net, valid, vy, weights, epoch)
            history[method].append(row)
            if best(history[method]) == row:
                saved[method] = weights.detach().clone()
        print(seed, "epoch", epoch, [(m, history[m][-1]["clean"], history[m][-1]["all_views"])
                                     for m in trainable], flush=True)

    files, train_hits = {}, {}
    for method, weights in saved.items():
        train_hits[method] = int((net.predict(clean, weights) == y).sum())
        if method != "original":
            path = out/f"{seed}-{method}.pt"
            with path.open("xb") as file:
                torch.save(dict(model, logic=dict(model["logic"], tables=weights.cpu())), file)
            files[method] = dict(file=path.name, seed=seed, sha256=b.digest(path))
    return dict(seed=seed, history=history, selected={m: best(history[m]) for m in METHODS},
                files=files, train_hits=train_hits)


def train(out, source, archive, device):
    g.configure(device)
    plan = recipe(source)
    tr, va = p.raw(archive, device)
    out.mkdir(parents=True, exist_ok=False)
    b.write(out/"plan.json", plan)
    runs = []
    for info in plan["models"]:
        model = load_model(source, info)
        if len(model["layers"]) != plan["depth"]:
            raise ValueError("Wrong baseline depth")
        run = fit(out, model, tr, va)
        b.write(out/f"{run['seed']}.json", run)
        runs.append(run)
    choice = choose(runs)
    b.write(out/"selection.json", dict(plan=plan, runs=runs, chosen=choice))
    print("Selected", choice, [r["selected"][choice] for r in runs], flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--archive", type=Path, default=b.ARCHIVE)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments()
    train(args.out, args.source, args.archive, args.device)
