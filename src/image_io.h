// Copyright 2026 Manojna Reddy Kamaram
//
// Minimal reader and writer for 8-bit grayscale PGM (P5) images.

#ifndef SRC_IMAGE_IO_H_
#define SRC_IMAGE_IO_H_

#include <cstdint>
#include <string>
#include <vector>

namespace batchfilter {

// A grayscale image stored row by row, one byte per pixel.
struct GrayImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> pixels;
};

// Reads a binary PGM (P5) file with maxval 255. Returns false on failure.
bool ReadPgm(const std::string& path, GrayImage* image);

// Writes a binary PGM (P5) file. Returns false on failure.
bool WritePgm(const std::string& path, const GrayImage& image);

// Returns the paths of all .pgm files in a directory, sorted by name.
std::vector<std::string> ListPgmFiles(const std::string& directory);

}  // namespace batchfilter

#endif  // SRC_IMAGE_IO_H_
