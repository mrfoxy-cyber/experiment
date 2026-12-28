"""Paired changes to reviewed 25×25 drawings, independent of the model."""
import torch
from torch.nn.functional import interpolate

from experiment import pixels
from network import SIDE, batch


def source_id(key):
    """T01.4@h13@left1 and T01.4@right2 both come from T01.4."""
    return key.partition("@")[0]


def _move(bits, dx, dy):
    result = ["0"] * (SIDE * SIDE)
    for i, pixel in enumerate(bits):
        if pixel == "1":
            y, x = divmod(i, SIDE)
            if not (0 <= x + dx < SIDE and 0 <= y + dy < SIDE):
                raise ValueError("Translation would clip ink")
            result[(y + dy) * SIDE + x + dx] = "1"
    return "".join(result)


def _shifts(items, distance):
    # One full block per direction, always in the original sample order.
    directions = (("right", 1, 0), ("left", -1, 0), ("down", 0, 1), ("up", 0, -1))
    return [(f"{key}@{name}{distance}", d, _move(bits, dx * distance, dy * distance))
            for name, dx, dy in directions for key, d, bits in items]


def _resize(image, height):
    rows, cols = image.nonzero(as_tuple=True)
    crop = image[rows.min():rows.max()+1, cols.min():cols.max()+1]
    width = max(1, round(height * crop.shape[1] / crop.shape[0]))
    if max(height, width) > SIDE:
        raise ValueError("Resizing would clip ink")
    coverage = interpolate(crop[None, None], size=(height, width), mode="bilinear",
                           align_corners=False, antialias=True)[0, 0]
    # Retain thin extremities when shrinking a binary source drawing.
    mask = coverage >= 1 / 3
    if not (mask[0].any() and mask[-1].any() and mask[:, 0].any() and mask[:, -1].any()):
        raise ValueError("Resampling lost the requested ink bounds")
    frame = torch.zeros_like(image)
    y, x = (SIDE - height) // 2, (SIDE - width) // 2
    frame[y:y+height, x:x+width] = mask
    return pixels(frame)


def _paired(items):
    images, _ = batch(items)
    groups = {"center": items, "shift1": _shifts(items, 1), "shift2": _shifts(items, 2)}
    for h in (13, 16, 22, 23):
        groups[f"resize{h}"] = [(f"{key}@h{h}", d, _resize(image, h))
                                for (key, d, _), image in zip(items, images)]
    return groups


def development(data, split):
    """Build only the requested fitting or selection examples."""
    if split not in ("train", "validation"):
        raise ValueError("Development requires train or validation")
    return _paired(data[split])


def benchmark(data):
    """Evaluation only. Preserve every reviewed noise sample and complete font triple."""
    groups = _paired(data["test"])
    for h in (13, 23):
        groups[f"both{h}"] = _shifts(groups[f"resize{h}"], 1)

    fonts = {13: {}, 19: {}, 23: {}}
    for item in data["unknown"]:
        key, digit, _ = item
        family, height = key.split(".")[0].split("-")
        fonts[int(height)][family, digit] = item
    pairs = sorted(set.intersection(*(set(group) for group in fonts.values())))
    for h, group in fonts.items():
        groups[f"font{h}"] = [group[p] for p in pairs]
    groups["noise"] = data["non_digits"]
    return groups
