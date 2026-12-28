"""Generate two balanced lessons from paths, independently of MNIST images and labels."""
import numpy as np
import torch


def arc(start, stop, cx=0., cy=0., rx=1., ry=1., steps=12):
    t = np.linspace(start, stop, steps+1)*np.pi
    return np.stack((cx+rx*np.cos(t), cy+ry*np.sin(t)), axis=1)


# A path is one continuous trace. Counts refer to these generated paths only.
STROKES = {
    "Horizontal": [[(-1, 0), (1, 0)]],
    "Vertical": [[(0, -1), (0, 1)]],
    "Rising": [[(-.8, .8), (.8, -.8)]],
    "Falling": [[(-.8, -.8), (.8, .8)]],
    "Arch": [arc(1, 2, cy=.48, ry=1.18)],
    "Bowl": [arc(0, 1, cy=-.48, ry=1.18)],
    "Open right": [arc(.5, 1.5, cx=.48, rx=1.18)],
    "Open left": [arc(-.5, .5, cx=-.48, rx=1.18)],
    "Two strokes": [[(-1, y), (1, y)] for y in (-.42, .42)],
    "Three strokes": [[(-1, y), (1, y)] for y in (-.75, 0, .75)],
}

SHAPES = {
    "Corner": [[(-.7, -1), (-.7, .8), (.9, .8)]],
    "Point": [[(-.9, -.9), (0, 1), (.9, -.9)]],
    "T junction": [[(-1, -.76), (1, -.76)], [(0, -.76), (0, 1)]],
    "Fork": [[(-.85, -.9), (0, 0), (.85, -.9)], [(0, 0), (0, 1)]],
    "Crossing": [[(-.82, -.92), (.82, .92)], [(-.82, .92), (.82, -.92)]],
    "Zigzag": [[(-1, -.75), (-.35, .76), (.35, -.76), (1, .75)]],
    "Closed loop": [arc(0, 2, rx=.78, steps=20)],
    "Two loops": [arc(.5, 2.5, cy=-.51, rx=.56, ry=.51),
                  arc(-.5, 1.5, cy=.51, rx=.62, ry=.51)],
    "Upper loop": [arc(0, 2, cy=-.4, rx=.65, ry=.56), [(.65, -.4), (.43, 1)]],
    "Lower loop": [arc(0, 2, cy=.4, rx=.65, ry=.56), [(-.65, .4), (-.43, -1)]],
}

LESSONS = {"strokes": STROKES, "shapes": SHAPES}
SEEDS = {"strokes": 4101, "shapes": 4102}
FIT, CHECK = 50000, 2500


def segments(paths):
    """Keep lifts between paths. Each row is a segment with two endpoints."""
    return np.concatenate([np.stack((p[:-1], p[1:]), axis=1) for p in paths])


def render(lines, settings, pixels):
    """Soft-edged ink from the shortest distance to any line segment."""
    sx, sy, angle, shear, tx, ty, radius, opacity, bend = settings.T[:, :, None, None]
    x, y = lines[None, ..., 0], lines[None, ..., 1]
    u = sx * (x + shear*y + bend*(y*y-.5))
    v = sy * (y - bend*(x*x-.5))
    c, s = angle.cos(), angle.sin()
    points = torch.stack((tx+c*u-s*v, ty+s*u+c*v), -1)
    start, end = points.unbind(dim=2)
    d = (end - start)[:, :, None]
    offset = pixels - start[:, :, None]
    fraction = ((offset*d).sum(-1, keepdim=True) / d.square().sum(-1, keepdim=True)).clamp(0, 1)
    dist = (offset - fraction*d).square().sum(-1).amin(1).sqrt().reshape(-1, 28, 28)
    return ((radius+.5-dist).clamp(0, 1)*opacity*255).round().byte()


@torch.no_grad()
def generate(lesson, split, device="cpu", count=None):
    if split not in ("train", "validation"):
        raise ValueError("Expected a training or validation split")
    if count is None:
        count = FIT if split == "train" else CHECK
    if count <= 0 or count % 10:
        raise ValueError("Balanced lessons require multiples of ten")
    rng = np.random.default_rng([SEEDS[lesson], int(split == "validation")])
    axis = torch.arange(28, dtype=torch.float32, device=device)
    pixels = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).reshape(1, 1, -1, 2)
    low = [6.1, 7.3, -.22, -.19, 12.1, 12.1, .85, .72, -.14]
    high = [9.3, 9.7, .22, .19, 14.9, 14.9, 1.85, 1., .14]
    examples = []
    for paths in LESSONS[lesson].values():
        lines = torch.as_tensor(segments(paths), dtype=torch.float32, device=device)
        settings = rng.uniform(low, high, size=(count//10, len(low)))
        settings = torch.as_tensor(settings, dtype=torch.float32, device=device)
        examples.append(torch.cat([render(lines, part, pixels) for part in settings.split(256)]))
    images = torch.stack(examples, 1).reshape(-1, 28, 28).cpu().numpy()
    labels = np.tile(np.arange(10, dtype=np.int64), count//10)
    return images, labels
