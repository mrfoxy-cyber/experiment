"""Directional conditional densities of MNIST chunk functions."""
import math

import torch
from torch.nn import functional as F

import chunk_digits as cd
from chunk_digits import cf


# Names indicate the sources, not where the scan is going.
CORNERS = ("above_left", "above_right", "below_left", "below_right")
AXES = ("left", "right", "above", "below")
DIRECTIONS = CORNERS + AXES
OFFSETS = dict(above=(-1, 0), below=(1, 0), left=(0, -1), right=(0, 1))
GROUPS = {"corners": CORNERS, "axes": AXES}
POOLS = ("geometric", "arithmetic")


def indices(direction):
    """Two source indices for each of the 16 targets. Index 16 denotes blank."""
    if direction in CORNERS:
        steps = [OFFSETS[d] for d in direction.split("_")]
    elif direction in AXES:
        dr, dc = OFFSETS[direction]
        steps = [(2*dr, 2*dc), (dr, dc)]
    else:
        raise ValueError(f"Unknown direction {direction}")
    def slot(r, c):
        return r*4+c if 0 <= r < 4 and 0 <= c < 4 else 16
    return [[slot(r+dr, c+dc) for dr, dc in steps] for r in range(4) for c in range(4)]


def windows(grid, direction):
    """Keep local x and y coordinates fixed, even for reverse directions."""
    if grid.ndim != 4 or grid.shape[1:] != (4, 4, 6):
        raise ValueError("Expected 4 x 4 grids of six coefficients")
    target = grid.flatten(1, 2)
    padded = F.pad(target, (0, 0, 0, 1))
    first, second = torch.tensor(indices(direction), device=grid.device).T
    return padded.index_select(1, first), padded.index_select(1, second), target


def log_density(grid, direction, tables, sigma=cd.SIGMA):
    """[image, digit, site]. Use one model per class and direction."""
    inputs = windows(grid, direction)
    if tables.shape != (10, cf.NEURONS, 7, 13):
        raise ValueError("Expected ten digit networks")
    def score(weights):
        f, z = cf.apply_tables(*inputs[:2], weights)
        e = cf.integral_error(f, inputs[2].unsqueeze(-2))
        return cf.log_joint(z, e, sigma).logsumexp(-1)
    return torch.stack([score(w) for w in tables.to(grid.device)], 1)


def combine(logs, pool):
    """Pool along the first (direction) dimension at each digit and site."""
    if pool == "geometric":
        return logs.mean(0)
    if pool == "arithmetic":
        return logs.logsumexp(0) - math.log(len(logs))
    raise ValueError(f"Unknown combination {pool}")


@torch.no_grad()
def scores(images, model, pool=None, device="cpu"):
    """Total log scores [image, digit]. Higher wins. Inputs are 28 x 28 bytes."""
    pool = model["pool"] if pool is None else pool
    tables = model["tables"].to(device)
    def batch(x):
        grid = cf.chunks(x.to(device))
        logs = torch.stack([log_density(grid, d, w, model["sigma"])
                            for d,w in zip(model["directions"], tables, strict=True)])
        return combine(logs, pool).sum(-1)
    return torch.cat([batch(x) for x in torch.as_tensor(images).split(1024)])


def predict(images, model, pool=None, device="cpu"):
    return scores(images, model, pool, device).argmax(1)
