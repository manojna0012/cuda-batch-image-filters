// Copyright 2026 Manojna Reddy Kamaram
//
// GPU image filters. Each function launches CUDA kernels on device buffers
// that already hold the image; the caller owns all device memory.

#ifndef SRC_FILTERS_H_
#define SRC_FILTERS_H_

#include <cstdint>
#include <string>

namespace batchfilter {

enum class FilterOp {
  kInvert,  // 255 - pixel
  kBlur,    // 3x3 Gaussian blur
  kSobel,   // Sobel edge magnitude
  kEdges,   // Gaussian blur followed by Sobel (less noisy edges)
};

// Parses "invert", "blur", "sobel" or "edges". Returns false if unknown.
bool ParseFilterOp(const std::string& name, FilterOp* op);

// Applies `op` to the width x height image in `d_input` and writes the
// result to `d_output`. `d_scratch` must be the same size as the image and
// is only used by multi-pass filters. Blocks until the GPU work is done.
void ApplyFilter(FilterOp op, const uint8_t* d_input, uint8_t* d_scratch,
                 uint8_t* d_output, int width, int height);

}  // namespace batchfilter

#endif  // SRC_FILTERS_H_
