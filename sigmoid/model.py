"""Inference on 25 x 25 ink coverage. The trained network stays frozen."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "combos"))
from backprop import DigitNet

THRESHOLD = 90 / 255


def ink_grid(images):
    """Use coverage to measure ink, with the old 90/255 cutoff only for locating the box."""
    flat = images.reshape(-1, 25, 25).cpu()
    grid = torch.zeros(len(flat), 49, dtype=flat.dtype)
    for i, image in enumerate(flat):
        y, x = torch.where(image >= THRESHOLD)
        if not len(y):
            y, x = torch.where(image > 0)
        if len(y):
            crop = image[y.min():y.max()+1, x.min():x.max()+1]
            grid[i] = F.adaptive_avg_pool2d(crop[None], (7, 7)).flatten()
    return grid.reshape(*images.shape[:-2], 49)


def coverage(images):
    """Float ink in [0,1] or uint8 ink in [0,255]. Zero means background."""
    x = torch.as_tensor(images)
    if x.ndim < 2 or x.shape[-2:] != (25, 25):
        raise ValueError("Expected 25 x 25 drawings")
    x = x.float() / 255 if x.dtype == torch.uint8 else x.float()
    if not ((x >= 0) & (x <= 1)).all():
        raise ValueError("Use finite ink fractions or 8-bit coverage")
    return x


class Curves(nn.Module):
    """Learn bottom, range, steepness and midpoint independently for every unit."""
    def __init__(self, size):
        super().__init__()
        self.lower = nn.Parameter(torch.zeros(size))
        self.log_range = nn.Parameter(torch.zeros(size))
        self.log_slope = nn.Parameter(torch.zeros(size))
        self.midpoint = nn.Parameter(torch.zeros(size))

    def forward(self, z):
        return self.lower + self.log_range.exp() * torch.sigmoid(
            self.log_slope.exp() * (z - self.midpoint))

    def values(self):
        return dict(lower=self.lower.tolist(), upper=(self.lower + self.log_range.exp()).tolist(),
                    slope=self.log_slope.exp().tolist(), midpoint=self.midpoint.tolist())


class FrozenDigits(nn.Module):
    def __init__(self, state, *, output_curves=False):
        super().__init__()
        weights = state["weights"]
        self.mode = state.get("mode", "grayscale")
        self.base = DigitNet(state["rules"], weights["grown.weight"].shape[0])
        self.base.load_state_dict(weights)
        self.base.requires_grad_(False).eval()
        self.hidden = Curves(self.base.head.in_features)
        self.output = Curves(10) if output_curves else None

    @torch.no_grad()
    def features(self, images):
        x = coverage(images)
        if self.mode == "binary":
            x = (x >= THRESHOLD).float()
        g = ink_grid(x)
        device = self.base.head.weight.device
        parts = [self.base.responses(a.to(device), b.to(device)) for a, b in zip(
            x.reshape(-1, 25, 25).split(256), g.reshape(-1, 49).split(256), strict=True)]
        return torch.cat(parts).reshape(*x.shape[:-2], -1)

    def scores(self, z):
        raw = self.base.head(self.hidden(z))
        return self.output(raw) if self.output is not None else raw

    def forward(self, images):
        return self.scores(self.features(images))

    @torch.inference_mode()
    def predict(self, images):
        return self(images).argmax(-1)


def load_model(path=ROOT / "run" / "grayscale_output.pt"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = FrozenDigits(state, output_curves=state["output"] is not None)
    model.hidden.load_state_dict(state["hidden"])
    if model.output is not None:
        model.output.load_state_dict(state["output"])
    return model.eval()
