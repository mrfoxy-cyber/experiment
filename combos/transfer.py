"""Paired, post-freeze tests on new transformations of the same test drawings."""
from itertools import product
from pathlib import Path

import numpy as np
import torch

from growth import SIZE, apply_slots, assigned, check_run
from lab import batch, benchmark, digest, reviewed
from parts_bench import _move, _resize, source_id

HEIGHTS = [14, 15, 17, 18, 20, 21]
DIAGONALS = [list(pair) for pair in product((-1, 1), repeat=2)]
STANDARD = ("center", "shift1", "shift2", "resize13", "resize16",
            "resize22", "resize23", "both13", "both23")


def _panels(data):
    """Each contiguous block is one view in the exact source order."""
    base = data["test"]
    x, y = batch(base)
    identities = [(k, d) for k, d, _ in base]
    if len(set(identities)) != len(base) or set(y.tolist()) != set(range(10)):
        raise ValueError("Missing or repeated source drawings")
    groups = benchmark(data)
    standard = [item for name in STANDARD for item in groups[name]]
    fresh = [(f"{k}@h{h}", d, _resize(image, h)) for h in HEIGHTS
             for (k, d, _), image in zip(base, x, strict=True)]
    fresh += [(f"{k}@d{dx},{dy}", d, _move(bits, dx, dy))
              for dx, dy in DIAGONALS for k, d, bits in base]
    rows = standard + fresh
    n = len(base)
    if (len(standard) != 21*n or len(set(k for k, _, _ in rows)) != len(rows)
            or [(source_id(k), d) for k, d, _ in rows] != identities*31):
        raise ValueError("Incomplete, duplicated or misaligned test views")
    # Distinct sources may coincide after resampling. Retain both observations.
    seen = {bits for _, _, bits in standard}
    for split in ("train", "validation"):
        previous = benchmark(dict(data, test=data[split]))
        seen.update(bits for name in STANDARD for _, _, bits in previous[name])
    unique = {bits for _, _, bits in fresh}
    if seen.intersection(unique):
        raise ValueError("Transfer pixels also occur in development or standard test views")
    return batch(rows)[0], y.numpy(), len(unique)


def _summary(bits, expected):
    """Arrays are indexed by switch, or by prefix width minus one for stable/agree."""
    same = (bits == bits[0]).all(0)
    correct = bits == expected
    always = correct.all(0)

    def side(mask):
        return dict(total=mask.sum(0).tolist(),
                    agree=(correct & mask).sum((0, 1)).tolist(),
                    always=(always & mask).sum(0).tolist())

    return dict(views_each=len(bits), total=len(expected),
                stable=same.cumprod(1).sum(0).tolist(),
                agree=always.cumprod(1).sum(0).tolist(),
                same_bits=same.sum(0).tolist(), match_bits=always.sum(0).tolist(),
                on=side(expected), off=side(~expected))


def _evaluate(path, images, labels, fingerprint):
    selection, slots = check_run(path)
    state = torch.load(path/f"network-{SIZE}.pt", map_location="cpu", weights_only=True)
    if state["review"] != fingerprint or len(slots) != SIZE:
        raise ValueError("Checkpoint does not match the paired review or network width")
    predictions = np.concatenate([apply_slots(x, slots)[0] for x in images.split(128)])
    bits = predictions.reshape(31, len(labels), SIZE)
    expected = assigned(labels, slots)
    center = bits[0]
    def recall(mask):
        return (((center == expected) & mask).sum(0) / mask.sum(0)).tolist()

    return dict(checkpoint_sha256=selection["checkpoint_sha256"],
                center=dict(on=center.sum(0).tolist(), agree=(center == expected).sum(0).tolist(),
                            on_total=expected.sum(0).tolist(), off_total=(~expected).sum(0).tolist(),
                            on_recall=recall(expected), off_recall=recall(~expected)),
                standard=_summary(bits[:21], expected),
                transfer=_summary(bits[[0, *range(21, 31)]], expected),
                sizes=_summary(bits[[0, *range(21, 27)]], expected),
                diagonal=_summary(bits[[0, *range(27, 31)]], expected))


@torch.no_grad()
def compare(old_path, new_path):
    """Return JSON-compatible metrics. Every panel includes its centered reference."""
    old, new = Path(old_path), Path(new_path)
    data = reviewed(old/"review.json")
    fingerprint = digest(data)
    if digest(reviewed(new/"review.json")) != fingerprint:
        raise ValueError("The two models use different reviewed examples")
    images, labels, unique = _panels(data)
    return dict(total=len(labels), heights=HEIGHTS, diagonals=DIAGONALS,
                unique_transfer_rasters=unique, review=fingerprint,
                old=_evaluate(old, images, labels, fingerprint),
                new=_evaluate(new, images, labels, fingerprint))
