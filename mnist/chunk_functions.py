"""Fit 7x7 patches and predict a distribution over the next quadratic surface."""
import math

import torch
from torch import nn
from torch.nn import functional as F


SIDE = 7
POWERS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
TERMS = len(POWERS)
NEURONS = 5


def basis(side=SIDE):
    """Monomials at pixel centers, ordered left to right, then top to bottom."""
    t = (torch.arange(side, dtype=torch.float64) + .5) / side
    y, x = torch.meshgrid(t, t, indexing="ij")
    return torch.stack([x**i * y**j for i, j in POWERS], -1).reshape(-1, TERMS)


DESIGN = basis()
FIT = torch.linalg.pinv(DESIGN).T.contiguous()
# G[p,q] is the exact integral of the product of two monomials on [0,1]^2.
# For row coefficients c, ||c L||^2 = c G c^T. This change of coordinates
# makes squared distance equal integrated function error during training.
GRAM = torch.tensor([[1 / ((i+k+1)*(j+l+1)) for k, l in POWERS]
                     for i, j in POWERS], dtype=torch.float64)
L = torch.linalg.cholesky(GRAM)


def fit(patches):
    """Floating point ink intensities [..., 7, 7] -> [..., 6] coefficients."""
    if patches.shape[-2:] != (SIDE, SIDE) or not patches.is_floating_point():
        raise ValueError("Expected floating point 7 x 7 chunks")
    return patches.flatten(-2) @ FIT.to(patches)


def chunks(images):
    """Each of the sixteen fits is local. No neighboring pixels enter a fit."""
    if images.ndim != 3 or images.shape[1:] != (28, 28) or images.dtype != torch.uint8:
        raise ValueError("Expected a batch of 28 x 28 byte images")
    return fit(images.unfold(1, SIDE, SIDE).unfold(2, SIDE, SIDE).float()/255)


def triples(coefficients):
    """Image-major order, then row, then the two left-to-right windows."""
    if coefficients.ndim != 4 or coefficients.shape[1:] != (4, 4, TERMS):
        raise ValueError("Expected a batch of 4 x 4 grids of six coefficients")
    return tuple(coefficients[:, :, i:i+2].reshape(-1, TERMS) for i in range(3))


def render(coefficients, side=SIDE):
    """Sample the surface without clipping. Clip only for display."""
    grid = DESIGN if side == SIDE else basis(side)
    return (coefficients @ grid.T.to(coefficients)).unflatten(-1, (side, side))


def integral_error(prediction, actual):
    return ((prediction - actual) @ L.to(prediction)).square().sum(-1)


def apply_tables(previous, current, tables):
    """Return all predicted coefficients and their logits before seeing the target."""
    if previous.shape != current.shape or previous.shape[-1:] != (TERMS,):
        raise ValueError("Expected two matching arrays of six coefficients")
    if tables.ndim != 3 or tables.shape[1:] != (TERMS+1, 2*TERMS+1) or len(tables) == 0:
        raise ValueError("Expected one 7 x 13 table per neuron")
    x = torch.cat((previous, current), -1).to(tables)
    w = tables.flatten(0, 1)
    out = F.linear(x, w[:, :-1], w[:, -1]).unflatten(-1, (len(tables), TERMS+1))
    return out[..., :TERMS], out[..., -1]


class Predictors(nn.Module):
    """Each 7 x 13 table maps two functions and a bias to a function and logit."""
    def __init__(self, count=NEURONS):
        super().__init__()
        self.tables = nn.Parameter(torch.empty(count, TERMS+1, 2*TERMS+1))
        nn.init.normal_(self.tables, std=.025)

    def forward(self, previous, current):
        return apply_tables(previous, current, self.tables)

    @torch.no_grad()
    def export(self, input_map):
        """Fold the training coordinates into ordinary monomial tables."""
        convert = torch.block_diag(torch.linalg.inv(L).T, torch.ones(1, 1, dtype=L.dtype))
        return convert @ self.tables.detach().cpu().double() @ input_map


def log_joint(logits, errors, sigma):
    """Log prior plus normalized Gaussian log density in integral coordinates."""
    if sigma <= 0 or not math.isfinite(sigma):
        raise ValueError("Expected a finite positive noise scale")
    normalizer = TERMS * (math.log(sigma) + .5*math.log(2*math.pi))
    return logits.log_softmax(-1) - errors / (2*sigma**2) - normalizer


def predict(previous, current, tables):
    """Predict from two raw coefficient vectors, with arbitrary batch dimensions."""
    surfaces, logits = apply_tables(previous, current, tables)
    return surfaces, logits.softmax(-1)
