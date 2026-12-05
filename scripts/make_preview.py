#!/usr/bin/env python3
"""Builds a before/after PNG grid so results can be viewed in a browser.

Each row shows one input image followed by the output of every filter.
Example:
  python3 scripts/make_preview.py --input_dir data/input/small \
      --output_root data/output/small --filters invert blur sobel edges \
      --rows 6 --out proof/preview_small.png
"""

import argparse
import os

import numpy as np
from PIL import Image, ImageDraw


def read_pgm(path):
    return np.array(Image.open(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_root", required=True,
                        help="folder holding one sub-folder per filter")
    parser.add_argument("--filters", nargs="+", required=True)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--tile", type=int, default=160,
                        help="size of each tile in the grid, in pixels")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    names = sorted(f for f in os.listdir(args.input_dir) if f.endswith(".pgm"))
    names = names[:args.rows]
    labels = ["input"] + args.filters
    label_height = 20
    grid = Image.new("L", (args.tile * len(labels),
                           label_height + args.tile * len(names)), 255)
    draw = ImageDraw.Draw(grid)
    for col, label in enumerate(labels):
        draw.text((col * args.tile + 5, 4), label, fill=0)

    for row, name in enumerate(names):
        stem = name[:-4]
        paths = [os.path.join(args.input_dir, name)] + [
            os.path.join(args.output_root, f, f"{stem}_{f}.pgm")
            for f in args.filters]
        for col, path in enumerate(paths):
            tile = Image.fromarray(read_pgm(path)).resize(
                (args.tile, args.tile), Image.NEAREST)
            grid.paste(tile, (col * args.tile, label_height + row * args.tile))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    grid.save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
