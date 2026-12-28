"""A binary second stage for the frozen four-corner chunk recognizer."""
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

import chunk_directions as dirs
from chunk_digits import b, cf

SOURCE = Path("run/chunk-directions")
WIDTHS = (128, 96)
GAPS = 4*16 + 4


def original():
    """Load the selected first stage without using any evaluation labels or scores."""
    path = SOURCE/"corners.pt"
    record = b.read(SOURCE/"results.json")
    if b.digest(path) != record["exports"]["corners"]:
        raise ValueError("The four-corner checkpoint changed")
    m = torch.load(path, weights_only=True, map_location="cpu")
    if m["directions"] != dirs.CORNERS or m["pool"] != "geometric":
        raise ValueError("Expected the geometric four-corner model")
    return m


class Inputs(NamedTuple):
    shape: torch.Tensor       # 16 quadratic functions in integral coordinates
    pair: torch.Tensor        # the two previous guesses in rank order
    gap: torch.Tensor         # evidence for candidate one minus candidate two

    def take(self, index):
        return Inputs(*(x[index] for x in self))


def shortlist(grid, logs):
    """logs is [direction, image, digit, site]. Labels never enter this function."""
    totals = dirs.combine(logs, "geometric").sum(-1)
    pair = totals.argsort(dim=1, descending=True, stable=True)[:, :2].contiguous()
    selected = logs.permute(1, 2, 0, 3).gather(1, pair[:, :, None, None].expand(-1,-1,4,16))
    diff = selected[:, 0] - selected[:, 1]
    # Compress extreme gaps without discarding the sign. Include both local
    # differences and each direction's overall margin.
    gap = torch.cat((diff.flatten(1), diff.sum(-1)/8), dim=1).asinh().float()
    shape = (grid.double() @ cf.L.to(grid.device)).flatten(1).float()
    return Inputs(shape, pair, gap)


@torch.no_grad()
def extract(images, first, device="cpu"):
    images = torch.as_tensor(images)
    if images.ndim != 3 or images.shape[1:] != (28, 28) or images.dtype != torch.uint8:
        raise ValueError("Expected a batch of 28 x 28 byte images")
    tables = first["tables"].to(device)
    def batch(x):
        grid = cf.chunks(x.to(device))
        logs = torch.stack([dirs.log_density(grid, d, w, first["sigma"])
                            for d,w in zip(first["directions"], tables, strict=True)])
        return shortlist(grid, logs)
    parts = [batch(x) for x in images.split(4096)]
    return Inputs(*(torch.cat(p) for p in zip(*parts, strict=True)))


def trainable(inputs, labels):
    """Discard pairs with no correct answer only for the binary loss."""
    match = inputs.pair == labels[:, None]
    keep = match.any(1)
    return inputs.take(keep), match[keep, 1].long()


class Chooser(nn.Module):
    """Score only the two supplied identities. Swapping them negates the margin."""
    def __init__(self):
        super().__init__()
        a, d = WIDTHS
        self.register_buffer("center", torch.zeros(96))
        self.register_buffer("scale", torch.ones(96))
        self.encoder = nn.Sequential(nn.Linear(96,a), nn.ReLU(), nn.Dropout(.18),
                                     nn.Linear(a,d), nn.ReLU(), nn.Dropout(.10))
        self.readout = nn.Embedding(10, d+1)
        nn.init.normal_(self.readout.weight, std=.05)
        self.evidence = nn.Linear(GAPS, 1, bias=False)
        nn.init.zeros_(self.evidence.weight)

    def normalize_from(self, x):
        self.center.copy_(x.mean(0))
        self.scale.copy_(x.std(0, unbiased=False).clamp_min(.04))

    def contributions(self, inputs):
        x, pair, gap = inputs
        hidden = self.encoder((x-self.center)/self.scale)
        # Index both readout vectors before their dot products. The eight
        # unselected digits cannot win, even if both finalists are wrong.
        w = self.readout(pair)
        diff = w[:, 0] - w[:, 1]
        shape = (diff[:, :-1]*hidden).sum(1) + diff[:, -1]
        return shape, self.evidence(gap).squeeze(1)

    def forward(self, inputs):
        shape, evidence = self.contributions(inputs)
        return shape + evidence


def decide(pair, margin):
    """Positive margin favors the first choice, including exact ties."""
    return torch.where(margin >= 0, pair[:,0], pair[:,1])


def restore(model, device="cpu"):
    net = Chooser()
    net.load_state_dict(model["chooser"])
    return net.to(device).eval()


@torch.no_grad()
def predict(images, model, device="cpu", details=False):
    """Return labels, or the two original candidates and both margin contributions."""
    inputs = extract(images, model["first"], device)
    shape, evidence = restore(model, device).contributions(inputs)
    final = decide(inputs.pair, shape+evidence)
    if details:
        return dict(pair=inputs.pair, shape=shape, evidence=evidence, prediction=final)
    return final
