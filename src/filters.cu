// Copyright 2026 Manojna Reddy Kamaram

#include "src/filters.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <string>

namespace batchfilter {

namespace {

constexpr int kBlockSize = 16;  // 16 x 16 = 256 threads per block

// Reads a pixel, clamping coordinates so the image edge is repeated.
__device__ int PixelAt(const uint8_t* image, int x, int y, int width,
                       int height) {
  x = min(max(x, 0), width - 1);
  y = min(max(y, 0), height - 1);
  return image[y * width + x];
}

// One thread per pixel: output = 255 - input.
__global__ void InvertKernel(const uint8_t* input, uint8_t* output, int width,
                             int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  output[y * width + x] = 255 - input[y * width + x];
}

// One thread per pixel: 3x3 Gaussian with weights [1 2 1; 2 4 2; 1 2 1] / 16.
__global__ void GaussianBlurKernel(const uint8_t* input, uint8_t* output,
                                   int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  const int kWeights[3][3] = {{1, 2, 1}, {2, 4, 2}, {1, 2, 1}};
  int sum = 0;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      sum += kWeights[dy + 1][dx + 1] *
             PixelAt(input, x + dx, y + dy, width, height);
    }
  }
  output[y * width + x] = static_cast<uint8_t>((sum + 8) / 16);
}

// One thread per pixel: gradient magnitude from the two 3x3 Sobel masks.
__global__ void SobelKernel(const uint8_t* input, uint8_t* output, int width,
                            int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  auto p = [&](int dx, int dy) {
    return PixelAt(input, x + dx, y + dy, width, height);
  };
  const int gx = -p(-1, -1) - 2 * p(-1, 0) - p(-1, 1) +
                 p(1, -1) + 2 * p(1, 0) + p(1, 1);
  const int gy = -p(-1, -1) - 2 * p(0, -1) - p(1, -1) +
                 p(-1, 1) + 2 * p(0, 1) + p(1, 1);
  const float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
  output[y * width + x] = static_cast<uint8_t>(fminf(magnitude, 255.0f));
}

}  // namespace

bool ParseFilterOp(const std::string& name, FilterOp* op) {
  if (name == "invert") {
    *op = FilterOp::kInvert;
  } else if (name == "blur") {
    *op = FilterOp::kBlur;
  } else if (name == "sobel") {
    *op = FilterOp::kSobel;
  } else if (name == "edges") {
    *op = FilterOp::kEdges;
  } else {
    return false;
  }
  return true;
}

void ApplyFilter(FilterOp op, const uint8_t* d_input, uint8_t* d_scratch,
                 uint8_t* d_output, int width, int height) {
  const dim3 block(kBlockSize, kBlockSize);
  const dim3 grid((width + kBlockSize - 1) / kBlockSize,
                  (height + kBlockSize - 1) / kBlockSize);

  switch (op) {
    case FilterOp::kInvert:
      InvertKernel<<<grid, block>>>(d_input, d_output, width, height);
      break;
    case FilterOp::kBlur:
      GaussianBlurKernel<<<grid, block>>>(d_input, d_output, width, height);
      break;
    case FilterOp::kSobel:
      SobelKernel<<<grid, block>>>(d_input, d_output, width, height);
      break;
    case FilterOp::kEdges:
      GaussianBlurKernel<<<grid, block>>>(d_input, d_scratch, width, height);
      SobelKernel<<<grid, block>>>(d_scratch, d_output, width, height);
      break;
  }
  cudaDeviceSynchronize();
}

}  // namespace batchfilter
