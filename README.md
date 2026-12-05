# CUDA Batch Image Filters

Applies GPU image filters (invert, Gaussian blur, Sobel edges, and blur +
Sobel "edges") to a whole folder of images in one run. It is tested on two
datasets:

- **Many small images:** 500 MNIST handwritten digits (28 × 28).
- **A few large images:** 10 synthetic 2048 × 2048 images with shapes,
  gradients and noise (about 42 megapixels in total).

All image processing runs in custom CUDA kernels. The CPU only reads and
writes files.

## Project structure

```
src/main.cu           Command-line parsing, batch loop, GPU timing, CSV log
src/filters.cu/.h     CUDA kernels: invert, 3x3 Gaussian blur, Sobel
src/image_io.cc/.h    PGM (P5) image reader/writer and folder listing
scripts/prepare_data.py  Downloads MNIST / generates large synthetic images
scripts/make_preview.py  Builds before/after PNG grids from the results
Makefile              Builds bin/batch_filter; `make lint` runs cpplint
run.sh                Builds, prepares data, runs all filters, packages proof
data/input, data/output  Images (created by run.sh, not committed)
proof/                Logs and previews from a run on a Tesla T4
```

## Requirements

- NVIDIA GPU with the CUDA toolkit (`nvcc`)
- Python 3 with `numpy` and `Pillow` (for the data and preview scripts)
- `zip`

Google Colab with a T4 GPU runtime has all of these already.

## Build and run

```bash
make          # builds bin/batch_filter
./run.sh      # does everything below and creates proof_of_execution.zip
```

`run.sh` does the following:
1. Prepares `data/input/small` (500 MNIST digits) and `data/input/large`
   (10 images of 2048 × 2048), unless they already exist.
2. Runs all four filters on both datasets and writes the results to
   `data/output/<dataset>/<filter>/`.
3. Saves the console output and per-image timing CSVs to `proof/`.
4. Builds PNG before/after grids (`proof/preview_*.png`), because browsers
   cannot display PGM files.
5. Copies sample before/after images to `proof/samples/` and zips `proof/`.

Dataset sizes can be changed with environment variables, e.g.
`SMALL_COUNT=1000 LARGE_COUNT=20 LARGE_SIZE=4096 ./run.sh`.

### Running the program directly

```bash
./bin/batch_filter --input_dir=data/input/large \
                   --output_dir=data/output/large/edges \
                   --filter=edges --log_file=proof/log_large_edges.csv
```

| Argument | Meaning | Default |
|---|---|---|
| `--input_dir` | folder of `.pgm` images to process | `data/input` |
| `--output_dir` | where filtered images are written (`<name>_<filter>.pgm`) | `data/output` |
| `--filter` | `invert`, `blur`, `sobel` or `edges` | `edges` |
| `--log_file` | CSV with size and copy/kernel times for every image | `proof/run_log.csv` |
| `--help` | prints usage | |

## How it works

For each image in the folder, the program:
1. Reads the PGM file on the CPU.
2. Copies it to the GPU (`cudaMemcpy`). The device buffers are allocated
   once and reused, and only grow if a bigger image appears.
3. Launches the filter on a 2D grid of 16 × 16 thread blocks, one thread per
   pixel:
   - **Invert:** `255 - p`.
   - **Gaussian blur:** 3 × 3 kernel `[1 2 1; 2 4 2; 1 2 1] / 16`.
   - **Sobel:** horizontal and vertical gradients, magnitude
     `sqrt(gx² + gy²)` clamped to 255.
   - **Edges:** blur into a scratch buffer, then Sobel on the blurred image,
     using two kernel launches.
   - At the borders, the edge pixel is repeated (clamped coordinates).
4. Copies the result back, writes `<name>_<filter>.pgm` and logs the
   copy-in, kernel and copy-out times measured with CUDA events.

At the end, it prints the total images, megapixels, kernel time and kernel
throughput.

## Code style

The C++/CUDA code follows the Google C++ Style Guide: 2-space indents,
80-column lines, `CamelCase` functions, `kConstant` names, header guards
and namespaces. `make lint` runs `cpplint` and reports no errors.

## Project description and lessons learned

**Goal.** I wanted to see how a GPU handles the same filter in two very
different workloads: hundreds of tiny images and a few large ones. I also
wanted the kernels written by hand, rather than calling a library, so I
could see exactly what every thread does.

**What I built.** Three CUDA kernels (invert, Gaussian blur, Sobel) and a
chained "edges" filter, wrapped in a command-line tool that processes a
whole folder, logs per-image timings, and a script that runs everything and
packages the results.

**Observations and lessons learned.**
- For the 28 × 28 MNIST digits, the kernel takes only microseconds. Most
  of the GPU time goes to the memory copies and launch overhead. Small
  images like these would be better processed in batches, by packing many
  digits into one buffer and launching one kernel for all of them.
- For the 2048 × 2048 images, the kernel time dominates and the GPU's
  throughput really shows. That's the workload GPUs are built for.
- Applying Sobel directly picks up the noise in the synthetic images. Blurring
  first ("edges") gives much cleaner outlines, at the cost of one more kernel
  launch.
- Reusing device buffers, instead of `cudaMalloc`/`cudaFree` for every
  image, avoided a lot of overhead in the small-image run.
- PGM is simple to read and write in C++, but browsers can't open it. So I
  added a script that turns the results into PNG grids for reviewers.

**Possible next steps.** Batch the small images into one launch, use
shared-memory tiles for the 3 × 3 stencils, overlap copies and kernels with
CUDA streams, and compare against NPP's built-in filters.
