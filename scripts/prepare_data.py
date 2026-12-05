#!/usr/bin/env python3
"""Creates input PGM images for batch_filter.

  --source mnist      Downloads the MNIST test set and saves the first COUNT
                      digits as 28x28 PGM files (hundreds of small images).
  --source synthetic  Generates COUNT large SIZE x SIZE test images with
                      shapes, gradients and noise (a few large images).

If the MNIST download fails, small synthetic images are generated instead.
"""

import argparse
import gzip
import os
import urllib.request

import numpy as np

MNIST_URL = ("https://storage.googleapis.com/cvdf-datasets/mnist/"
             "t10k-images-idx3-ubyte.gz")


def write_pgm(path, image):
    height, width = image.shape
    with open(path, "wb") as f:
        f.write(f"P5\n{width} {height}\n255\n".encode())
        f.write(image.astype(np.uint8).tobytes())


def load_mnist(count):
    with urllib.request.urlopen(MNIST_URL, timeout=30) as response:
        raw = gzip.decompress(response.read())
    # IDX format: 16-byte header, then 28x28 unsigned bytes per image.
    images = np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(-1, 28, 28)
    return images[:count]


def synthetic_image(size, rng):
    y, x = np.mgrid[0:size, 0:size]
    image = (x + y) * (120.0 / (2 * size))            # background gradient
    for _ in range(12):                                # random circles
        cx, cy = rng.integers(0, size, 2)
        r = rng.integers(size // 20, size // 6)
        image[(x - cx) ** 2 + (y - cy) ** 2 < r * r] = rng.integers(60, 256)
    for _ in range(8):                                 # random rectangles
        x0, y0 = rng.integers(0, size - size // 8, 2)
        w, h = rng.integers(size // 20, size // 5, 2)
        image[y0:y0 + h, x0:x0 + w] = rng.integers(0, 200)
    image += rng.normal(0, 12, image.shape)            # sensor-style noise
    return np.clip(image, 0, 255)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["mnist", "synthetic"],
                        default="mnist")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--size", type=int, default=2048,
                        help="side length for synthetic images")
    parser.add_argument("--output_dir", default="data/input/small")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    if args.source == "mnist":
        try:
            images = load_mnist(args.count)
            prefix = "mnist"
        except Exception as error:  # pylint: disable=broad-except
            print(f"MNIST download failed ({error}); using synthetic images")
            images = [synthetic_image(128, rng) for _ in range(args.count)]
            prefix = "synthetic_small"
    else:
        images = [synthetic_image(args.size, rng) for _ in range(args.count)]
        prefix = f"synthetic_{args.size}"

    for i, image in enumerate(images):
        write_pgm(os.path.join(args.output_dir, f"{prefix}_{i:04d}.pgm"), image)
    print(f"Wrote {len(images)} images to {args.output_dir}")


if __name__ == "__main__":
    main()
