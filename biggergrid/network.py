"""25×25 shape reconstruction. Commands only run on a completed review."""
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F

SIDE = 25
PIXELS = SIDE * SIDE


class ShapeNet(nn.Module):
    """Predict 625 pixels from the input alone. The target label is never an input."""
    def __init__(self, hidden=1):
        super().__init__()
        self.encode = nn.Linear(PIXELS, hidden)
        self.draw = nn.Linear(hidden, PIXELS)

    @property
    def hidden(self):
        return self.encode.out_features

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (SIDE, SIDE):
            raise ValueError("Expected a batch of 25 by 25 grids")
        h = self.encode(x.flatten(1)).sigmoid()
        return self.draw(h).reshape_as(x)


def batch(items):
    if not items:
        raise ValueError("No approved examples in this set")
    x = torch.tensor([[int(c) for c in bits] for _, _, bits in items], dtype=torch.float32)
    return x.view(-1, SIDE, SIDE), torch.tensor([label for _,label,_ in items])


def targets(data):
    if [d for _, d, _ in data["targets"]] != list(range(10)):
        raise ValueError("A target is missing. Revise any rejected reference shape before fitting.")
    return batch(data["targets"])[0]


def overlap(drawings, reference):
    """Intersection over union for every drawing and every nonblank target."""
    a, b = drawings.flatten(1).float(), reference.flatten(1).float()
    common = a @ b.T
    return common / (a.sum(1,keepdim=True) + b.sum(1) - common).clamp_min(1)


def classify(matrix, minimum=0.0):
    """An ambiguous or weak match is Unknown (-1). No expected label is used."""
    best = matrix.max(dim=1, keepdim=True).values
    unique = (matrix == best).sum(1) == 1
    return torch.where(unique & (best.squeeze(1)>=minimum), matrix.argmax(dim=1), -1)


def scores(drawings, reference, labels, minimum=0.0):
    if (labels<0).any():
        raise ValueError("Unknown has no pixel target")
    matrix = overlap(drawings, reference)
    winner = classify(matrix, minimum)
    iou = matrix.gather(1, labels[:,None]).squeeze(1)
    return winner, iou


@dataclass(frozen=True)
class Growth:
    max_hidden: int = 64
    budget: int = 12000
    window: int = 25
    patience: int = 2
    relative_gain: float = 0.01
    trial_steps: int = 120
    frozen_steps: int = 60
    min_gain: float = 0.002
    max_rejections: int = 2

    def __post_init__(self):
        if min(self.max_hidden, self.budget, self.window, self.patience, self.max_rejections) < 1:
            raise ValueError("Growth limits must be positive")
        if not (2 <= self.frozen_steps < self.trial_steps):
            raise ValueError("A trial needs at least two isolated updates and one joint update")
        if not (0 < self.relative_gain < 1 and 0 < self.min_gain <= 1):
            raise ValueError("Invalid improvement threshold")


class Development:
    """Expose only the two development splits and their shared reconstruction targets."""
    def __init__(self, data):
        self.ref = targets(data)
        for name in ("train", "validation"):
            if {d for _, d, _ in data[name]} != set(range(10)):
                raise ValueError(f"{name} needs at least one approved example of each digit")
        self.x, self.y = batch(data["train"])
        self.expected = self.ref[self.y]
        self.vx, self.vy = batch(data["validation"])

    @torch.no_grad()
    def validation(self, model):
        pixels = model(self.vx) >= 0
        return scores(pixels, self.ref, self.vy)[1].mean().item()

    @torch.no_grad()
    def cutoff(self, model):
        matches = overlap(model(self.vx) >= 0, self.ref).amax(dim=1).sort().values
        return matches[len(matches)//20].item()


@torch.no_grad()
def propose(parent, dev, rank=0):
    """Use training gradients to initialize a new feature with zero outgoing weights."""
    # A per-example gradient of BCE w.r.t. each decoder bias, up to a common factor.
    residual = (parent(dev.x).sigmoid() - dev.expected).flatten(1)
    gradients = torch.stack([residual[dev.y == i].mean(0) for i in range(10)])
    pairs = list(combinations(range(10), 2))
    dots = gradients @ gradients.T
    conflicting = [p for p in pairs if dots[p].item() < -1e-8]
    # Strong opposing gradients first. When none oppose, try dissimilar errors.
    order = sorted(conflicting, key=lambda p: dots[p].item())
    distance = torch.cdist(gradients, gradients)
    order += sorted((p for p in pairs if p not in conflicting),
                    key=lambda p: -distance[p].item())
    a, b = order[rank % len(order)]
    if dots[b,b] > dots[a,a]:
        a, b = b, a
    # Fit a selective initial sigmoid to the higher-error member of the pair.
    # Ridge regression uses only training pixels, with an unpenalized intercept.
    inputs = dev.x.flatten(1)
    center = inputs.mean(0)
    x = inputs - center
    desired = (dev.y == a).float() * 10 - 5
    alpha = torch.linalg.solve(x @ x.T + 5 * torch.eye(len(x)), desired - desired.mean())
    direction = x.T @ alpha
    child = ShapeNet(parent.hidden + 1)
    child.encode.weight[:-1].copy_(parent.encode.weight)
    child.encode.bias[:-1].copy_(parent.encode.bias)
    child.draw.weight[:, :-1].copy_(parent.draw.weight)
    child.draw.bias.copy_(parent.draw.bias)
    child.encode.weight[-1].copy_(direction)
    child.encode.bias[-1].copy_(desired.mean() - direction.dot(center))
    child.draw.weight[:, -1].zero_()
    # Record which output pixel the two labels most strongly disagree on.
    index = (gradients[a] - gradients[b]).abs().argmax().item()
    return child, dict(pair=[a,b], conflicts=len(conflicting),
                       focus_pixel=[index//SIDE+1, index%SIDE+1])


def update(model, optimizer, dev, isolated=False):
    optimizer.zero_grad()
    loss = F.binary_cross_entropy_with_logits(model(dev.x), dev.expected)
    loss.backward()
    if isolated:
        # A fresh Adam with no weight decay or old moments makes these rows immutable.
        model.encode.weight.grad[:-1].zero_()
        model.encode.bias.grad[:-1].zero_()
        model.draw.weight.grad[:, :-1].zero_()
        model.draw.bias.grad = None
    optimizer.step()
    return loss.item()


@dataclass
class Snapshot:
    model: ShapeNet
    iou: float
    epoch: int


def optimize(model, dev, steps, *, parent=None, freeze=0, plateau=None):
    """Select by IoU. During plateau detection, retain recent ties for further training."""
    best = parent
    previous, stale = None, 0
    if freeze:
        # Keep the new feature selective while its outgoing weights leave zero.
        optimizer = torch.optim.Adam([dict(params=model.encode.parameters(), lr=0.0005),
                                      dict(params=model.draw.parameters(), lr=0.08)])
    for step in range(1, steps+1):
        if step == freeze+1:
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        loss = update(model, optimizer, dev, isolated=step <= freeze)
        value = dev.validation(model)
        if best is None or value > best.iou or (plateau and value == best.iou):
            best = Snapshot(deepcopy(model), value, (parent.epoch if parent else 0)+step)
        if plateau and best.iou == 1.0:
            return best, step, False
        if plateau and step % plateau.window == 0:
            if previous is not None and loss >= previous * (1 - plateau.relative_gain):
                stale += 1
            else:
                stale = 0
            previous = loss
            if stale >= plateau.patience:
                return best, step, True
    return best, steps, False


def record(decision, kept, updates, **info):
    return dict(decision=decision, hidden=kept.model.hidden, iou=kept.iou,
                updates=updates, candidate_iou=info.pop("candidate_iou", None),
                control_iou=info.pop("control_iou", None), **info)


def checkpoint(name, best, dev, history, stop, **metadata):
    model = best.model
    return dict(name=name, hidden=model.hidden, weights=model.state_dict(),
                parameters=sum(p.numel() for p in model.parameters()), epoch=best.epoch,
                validation_iou=best.iou, minimum=dev.cutoff(model), history=history,
                updates=history[-1]["updates"], stop=stop, seed=183, **metadata)


def fit_fixed(data, epochs=200, name="Fixed 32"):
    """Original fixed-width baseline with its original seed, training and selection."""
    if epochs <= 0:
        raise ValueError("Epochs must be positive")
    dev = Development(data)
    torch.manual_seed(183)
    best, steps, _ = optimize(ShapeNet(32), dev, epochs)
    return checkpoint(name, best, dev, [record("fixed", best, steps)],
                      f"Completed {steps} updates")


def select_trial(parent, control, candidate, min_gain):
    """Reward an added feature only if it beats both alternatives."""
    if candidate.iou >= max(parent.iou, control.iou) + min_gain:
        return "grow", candidate
    if control.iou > parent.iou:
        return "continue", control
    return "reject", parent


def fit(data, config=Growth(), progress=None):
    """Begin with one hidden neuron. Use a matched, reversible trial at every plateau."""
    dev = Development(data)
    torch.manual_seed(183)
    history = []
    best = None
    used = rejected = 0

    def log(decision, **details):
        entry = record(decision, best, used, **details)
        history.append(entry)
        if progress:
            progress(entry)

    while True:
        model = deepcopy(best.model) if best is not None else ShapeNet(1)
        best, steps, stalled = optimize(model, dev, config.budget-used,
                                         parent=best, plateau=config)
        used += steps
        log("continue" if history else "initial", plateau=stalled)
        if best.iou >= 1.0:
            stop = "All validation shapes exactly reproduced"
            break
        if best.model.hidden >= config.max_hidden:
            stop = "Reached the hidden neuron limit"
            break
        if not stalled or used + 2*config.trial_steps > config.budget:
            stop = "Reached the training budget or insufficient steps for a full trial"
            break

        parent = best
        child, focus = propose(parent.model, dev, rank=rejected)
        # Both optimizers start fresh and see exactly the same examples and updates.
        control, _, _ = optimize(deepcopy(parent.model), dev, config.trial_steps, parent=parent)
        candidate, _, _ = optimize(child, dev, config.trial_steps, freeze=config.frozen_steps)
        candidate.epoch += parent.epoch
        used += 2*config.trial_steps
        decision, best = select_trial(parent, control, candidate, config.min_gain)
        log(decision, parent_iou=parent.iou, control_iou=control.iou,
            candidate_iou=candidate.iou, **focus)
        rejected = 0 if decision == "grow" else rejected+1
        if best.iou >= 1.0:
            stop = "All validation shapes exactly reproduced"
            break
        if rejected >= config.max_rejections:
            stop = f"{rejected} consecutive trials without sufficient benefit from growth"
            break
        if used == config.budget:
            stop = "Reached the training budget"
            break
    return checkpoint("Adaptive", best, dev, history, stop, config=asdict(config))


def restore(saved):
    """Also load a fixed-width checkpoint created before growth metadata existed."""
    width = saved["weights"]["encode.weight"].shape[0]
    if saved.get("hidden",width) != width:
        raise ValueError("Inconsistent checkpoint width")
    model = ShapeNet(width)
    model.load_state_dict(saved["weights"])
    return model.eval()


if __name__ == "__main__":
    from experiment import main
    main()
