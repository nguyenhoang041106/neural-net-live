"""Writes data/digits.txt from the MNIST files.

12,000 of the 70,000 digits: every 6th of the 60,000 for training and every 5th
of the 10,000 for testing, so the training and the test digits come from
different writers, as in MNIST itself.

Grey has 16 levels here instead of 256. A digit is packed as a row of half
bytes: 1 to 15 is a dot of that darkness, 0 is followed by two half bytes that
say how many empty dots come next (1 to 255). First come the labels, two to a
byte, then the digits, all as base64.

Usage: python tools/make-digits.py FOLDER_WITH_THE_FOUR_GZ_FILES
"""
import base64
import gzip
import pathlib
import sys


def read(folder, name, head):
    return gzip.decompress((folder / name).read_bytes())[head:]


def pack(dots):
    halves, i = [], 0
    while i < 784:
        if dots[i]:
            halves.append(dots[i])
            i += 1
        else:
            n = 0
            while i < 784 and not dots[i] and n < 255:
                n += 1
                i += 1
            halves += [0, n >> 4, n & 15]
    return halves


def pairs(halves):
    halves = halves + [0] * (len(halves) % 2)
    return bytes(a << 4 | b for a, b in zip(halves[::2], halves[1::2]))


folder = pathlib.Path(sys.argv[1])
lines = []
for images, labels, step in [("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", 6),
                             ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz", 5)]:
    x, y = read(folder, images, 16), read(folder, labels, 8)
    picked = range(0, len(y), step)
    halves = []
    for i in picked:
        halves += pack([(v * 15 + 127) // 255 for v in x[i * 784:(i + 1) * 784]])
    lines += [str(len(picked)), base64.b64encode(pairs([y[i] for i in picked])).decode(), base64.b64encode(pairs(halves)).decode()]
out = pathlib.Path(__file__).parent.parent / "data" / "digits.txt"
out.write_text("\n".join(lines) + "\n")
print(out, round(out.stat().st_size / 1024), "kB")
