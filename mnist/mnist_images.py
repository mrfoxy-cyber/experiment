"""Compact labels and a grayscale image atlas for standalone MNIST reports."""
import struct
import zlib

import numpy as np


def digits(x):
    return "".join(str(int(v)) for v in x)


def gray_png(atlas):
    """Encode the uint8 grayscale atlas with unfiltered rows, without image libraries."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data))

    h, w = atlas.shape
    header = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    rows = np.pad(atlas, ((0, 0), (1, 0))).tobytes()
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
