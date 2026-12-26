"""Draws icon-SIZE.png from the logo's six points, without any library: python make_icons.py"""
import pathlib
import struct
import zlib

LOGO = [(0, 0), (71, 39), (120, 126), (169, 39), (240, 0), (120, 156)]  # as in logo.svg
BACK, INDIGO = (0x0B, 0x0F, 0x17), (0x81, 0x8C, 0xF8)
SUB = 8  # lines a pixel; along a line the coverage is exact


def coverage(size, width):
    s = size * width / 240
    points = [(x * s + (size - 240 * s) / 2, y * s + (size - 156 * s) / 2) for x, y in LOGO]
    rows = []
    for y in range(size):
        row = [0.0] * size
        for k in range(SUB):
            at, cuts = y + (k + 0.5) / SUB, []
            for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
                if (y0 <= at) != (y1 <= at):
                    cuts.append(x0 + (at - y0) * (x1 - x0) / (y1 - y0))
            cuts.sort()
            for a, b in zip(cuts[::2], cuts[1::2]):
                for x in range(int(a), min(int(b) + 1, size)):
                    row[x] += max(0.0, min(b, x + 1) - max(a, x)) / SUB
        rows.append(row)
    return rows


def chunk(name, data):
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


for size, width in ((512, 0.64), (256, 0.66), (64, 0.78), (32, 0.86)):
    raw = b"".join(b"\0" + bytes(round(b + (f - b) * c) for c in row for b, f in zip(BACK, INDIGO)) for row in coverage(size, width))
    (pathlib.Path(__file__).parent / f"icon-{size}.png").write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", size, size, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
