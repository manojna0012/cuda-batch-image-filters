// Copyright 2026 Manojna Reddy Kamaram
//
// batch_filter: applies a GPU image filter to every PGM image in a directory.
//
// Usage:
//   batch_filter --input_dir=data/input --output_dir=data/output
//                --filter=edges --log_file=proof/run_log.csv

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "src/filters.h"
#include "src/image_io.h"

namespace batchfilter {
namespace {

struct Options {
  std::string input_dir = "data/input";
  std::string output_dir = "data/output";
  std::string filter_name = "edges";
  std::string log_file = "proof/run_log.csv";
};

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s [options]\n"
      "  --input_dir=DIR    folder of .pgm images (default data/input)\n"
      "  --output_dir=DIR   folder to write results to (default data/output)\n"
      "  --filter=NAME      invert | blur | sobel | edges (default edges)\n"
      "  --log_file=PATH    per-image timing CSV (default proof/run_log.csv)\n"
      "  --help             show this message\n",
      program);
}

// Parses --name=value flags. Returns false if the program should exit.
bool ParseOptions(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const size_t eq = arg.find('=');
    const std::string key = arg.substr(0, eq);
    const std::string value = eq == std::string::npos ? "" : arg.substr(eq + 1);
    if (key == "--help") {
      PrintUsage(argv[0]);
      return false;
    } else if (key == "--input_dir") {
      options->input_dir = value;
    } else if (key == "--output_dir") {
      options->output_dir = value;
    } else if (key == "--filter") {
      options->filter_name = value;
    } else if (key == "--log_file") {
      options->log_file = value;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      PrintUsage(argv[0]);
      std::exit(EXIT_FAILURE);
    }
  }
  return true;
}

void CheckCuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA error during %s: %s\n", what,
                 cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

// Returns "dir/name_filter.pgm" for an input path "anything/name.pgm".
std::string OutputPath(const std::string& input_path,
                       const std::string& output_dir,
                       const std::string& filter_name) {
  const size_t slash = input_path.find_last_of('/');
  std::string base =
      slash == std::string::npos ? input_path : input_path.substr(slash + 1);
  base = base.substr(0, base.size() - 4);  // drop ".pgm"
  return output_dir + "/" + base + "_" + filter_name + ".pgm";
}

float ElapsedMs(cudaEvent_t start, cudaEvent_t stop) {
  float ms = 0.0f;
  CheckCuda(cudaEventElapsedTime(&ms, start, stop), "event timing");
  return ms;
}

int Run(const Options& options) {
  FilterOp op;
  if (!ParseFilterOp(options.filter_name, &op)) {
    std::fprintf(stderr, "Unknown filter: %s\n", options.filter_name.c_str());
    return EXIT_FAILURE;
  }

  const std::vector<std::string> inputs = ListPgmFiles(options.input_dir);
  if (inputs.empty()) {
    std::fprintf(stderr, "No .pgm files found in %s\n",
                 options.input_dir.c_str());
    return EXIT_FAILURE;
  }

  cudaDeviceProp device;
  CheckCuda(cudaGetDeviceProperties(&device, 0), "device query");
  std::printf("Device: %s\n", device.name);
  std::printf("Filter: %s | images: %zu | input: %s | output: %s\n",
              options.filter_name.c_str(), inputs.size(),
              options.input_dir.c_str(), options.output_dir.c_str());

  std::ofstream log(options.log_file);
  log << "file,width,height,copy_in_ms,kernel_ms,copy_out_ms\n";

  // Device buffers are reused across images and only grow when needed.
  uint8_t* d_input = nullptr;
  uint8_t* d_scratch = nullptr;
  uint8_t* d_output = nullptr;
  size_t capacity = 0;

  cudaEvent_t start, copied_in, filtered, copied_out;
  CheckCuda(cudaEventCreate(&start), "event create");
  CheckCuda(cudaEventCreate(&copied_in), "event create");
  CheckCuda(cudaEventCreate(&filtered), "event create");
  CheckCuda(cudaEventCreate(&copied_out), "event create");

  int processed = 0;
  int64_t total_pixels = 0;
  float total_kernel_ms = 0.0f;
  float total_gpu_ms = 0.0f;

  for (const std::string& path : inputs) {
    GrayImage image;
    if (!ReadPgm(path, &image)) {
      std::fprintf(stderr, "Skipping unreadable file %s\n", path.c_str());
      continue;
    }
    const size_t bytes = image.pixels.size();
    if (bytes > capacity) {
      cudaFree(d_input);
      cudaFree(d_scratch);
      cudaFree(d_output);
      CheckCuda(cudaMalloc(&d_input, bytes), "cudaMalloc");
      CheckCuda(cudaMalloc(&d_scratch, bytes), "cudaMalloc");
      CheckCuda(cudaMalloc(&d_output, bytes), "cudaMalloc");
      capacity = bytes;
    }

    cudaEventRecord(start);
    CheckCuda(cudaMemcpy(d_input, image.pixels.data(), bytes,
                         cudaMemcpyHostToDevice),
              "copy to GPU");
    cudaEventRecord(copied_in);
    ApplyFilter(op, d_input, d_scratch, d_output, image.width, image.height);
    CheckCuda(cudaGetLastError(), "filter kernel");
    cudaEventRecord(filtered);
    GrayImage result = image;
    CheckCuda(cudaMemcpy(result.pixels.data(), d_output, bytes,
                         cudaMemcpyDeviceToHost),
              "copy from GPU");
    cudaEventRecord(copied_out);
    cudaEventSynchronize(copied_out);

    const float copy_in_ms = ElapsedMs(start, copied_in);
    const float kernel_ms = ElapsedMs(copied_in, filtered);
    const float copy_out_ms = ElapsedMs(filtered, copied_out);

    const std::string out_path =
        OutputPath(path, options.output_dir, options.filter_name);
    if (!WritePgm(out_path, result)) {
      std::fprintf(stderr, "Could not write %s\n", out_path.c_str());
      return EXIT_FAILURE;
    }

    log << path << "," << image.width << "," << image.height << ","
        << copy_in_ms << "," << kernel_ms << "," << copy_out_ms << "\n";
    ++processed;
    total_pixels += static_cast<int64_t>(bytes);
    total_kernel_ms += kernel_ms;
    total_gpu_ms += copy_in_ms + kernel_ms + copy_out_ms;
  }

  cudaFree(d_input);
  cudaFree(d_scratch);
  cudaFree(d_output);
  cudaEventDestroy(start);
  cudaEventDestroy(copied_in);
  cudaEventDestroy(filtered);
  cudaEventDestroy(copied_out);

  std::printf("Processed %d images (%.2f megapixels)\n", processed,
              total_pixels / 1.0e6);
  std::printf("Kernel time: %.2f ms | GPU time incl. copies: %.2f ms\n",
              total_kernel_ms, total_gpu_ms);
  if (total_kernel_ms > 0.0f) {
    std::printf("Kernel throughput: %.1f megapixels/s\n",
                total_pixels / 1.0e3 / total_kernel_ms);
  }
  std::printf("Per-image log written to %s\n", options.log_file.c_str());
  return processed > 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace
}  // namespace batchfilter

int main(int argc, char** argv) {
  batchfilter::Options options;
  if (!batchfilter::ParseOptions(argc, argv, &options)) return EXIT_SUCCESS;
  return batchfilter::Run(options);
}
