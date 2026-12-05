#!/usr/bin/env bash
# Builds the program, prepares the two datasets (if missing), runs every
# filter on them, makes before/after previews and packages the proof.
set -euo pipefail
cd "$(dirname "$0")"

SMALL_COUNT=${SMALL_COUNT:-500}   # number of small MNIST images
LARGE_COUNT=${LARGE_COUNT:-10}    # number of large synthetic images
LARGE_SIZE=${LARGE_SIZE:-2048}    # side length of the large images
FILTERS="invert blur sobel edges"

make

# 1. Input data
if [ -z "$(ls data/input/small/*.pgm 2>/dev/null)" ]; then
  python3 scripts/prepare_data.py --source mnist --count "$SMALL_COUNT" \
      --output_dir data/input/small
fi
if [ -z "$(ls data/input/large/*.pgm 2>/dev/null)" ]; then
  python3 scripts/prepare_data.py --source synthetic --count "$LARGE_COUNT" \
      --size "$LARGE_SIZE" --output_dir data/input/large
fi

# 2. Run every filter on both datasets
mkdir -p proof
: > proof/console_output.txt
for dataset in small large; do
  for filter in $FILTERS; do
    out="data/output/$dataset/$filter"
    mkdir -p "$out"
    echo "=== dataset=$dataset filter=$filter ===" | tee -a proof/console_output.txt
    ./bin/batch_filter --input_dir="data/input/$dataset" --output_dir="$out" \
        --filter="$filter" --log_file="proof/log_${dataset}_${filter}.csv" \
        | tee -a proof/console_output.txt
  done
done

# 3. Before/after previews (PGM does not open in a browser, PNG does)
python3 scripts/make_preview.py --input_dir data/input/small \
    --output_root data/output/small --filters $FILTERS --rows 8 --tile 96 \
    --out proof/preview_small_mnist.png
python3 scripts/make_preview.py --input_dir data/input/large \
    --output_root data/output/large --filters $FILTERS --rows 3 --tile 320 \
    --out proof/preview_large_synthetic.png

# 4. Package proof: logs, previews and a sample of input/output images
rm -rf proof/samples && mkdir -p proof/samples
for f in $(ls data/input/small | head -5) $(ls data/input/large | head -2); do
  stem="${f%.pgm}"
  dataset=small; [ -f "data/input/large/$f" ] && dataset=large
  cp "data/input/$dataset/$f" "proof/samples/${stem}_before.pgm"
  cp "data/output/$dataset/edges/${stem}_edges.pgm" \
     "proof/samples/${stem}_after_edges.pgm"
done
rm -f proof_of_execution.zip
zip -qr proof_of_execution.zip proof
echo "Done. Proof packaged in proof_of_execution.zip"
