// Copyright 2026 Manojna Reddy Kamaram

#include "src/image_io.h"

#include <dirent.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <string>
#include <vector>

namespace batchfilter {

namespace {

// Reads the next whitespace-separated header token, skipping '#' comments.
bool NextHeaderToken(std::istream* in, std::string* token) {
  token->clear();
  char c;
  while (in->get(c)) {
    if (c == '#') {
      std::string ignored;
      std::getline(*in, ignored);
    } else if (!isspace(static_cast<unsigned char>(c))) {
      token->push_back(c);
      break;
    }
  }
  while (in->get(c) && !isspace(static_cast<unsigned char>(c))) {
    token->push_back(c);
  }
  return !token->empty();
}

bool HasPgmExtension(const std::string& name) {
  const std::string kExt = ".pgm";
  return name.size() > kExt.size() &&
         name.compare(name.size() - kExt.size(), kExt.size(), kExt) == 0;
}

}  // namespace

bool ReadPgm(const std::string& path, GrayImage* image) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;

  std::string magic, width, height, maxval;
  if (!NextHeaderToken(&in, &magic) || magic != "P5") return false;
  if (!NextHeaderToken(&in, &width) || !NextHeaderToken(&in, &height) ||
      !NextHeaderToken(&in, &maxval)) {
    return false;
  }
  if (std::stoi(maxval) != 255) return false;

  image->width = std::stoi(width);
  image->height = std::stoi(height);
  image->pixels.resize(static_cast<size_t>(image->width) * image->height);
  in.read(reinterpret_cast<char*>(image->pixels.data()),
          static_cast<std::streamsize>(image->pixels.size()));
  return static_cast<size_t>(in.gcount()) == image->pixels.size();
}

bool WritePgm(const std::string& path, const GrayImage& image) {
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  out << "P5\n" << image.width << " " << image.height << "\n255\n";
  out.write(reinterpret_cast<const char*>(image.pixels.data()),
            static_cast<std::streamsize>(image.pixels.size()));
  return static_cast<bool>(out);
}

std::vector<std::string> ListPgmFiles(const std::string& directory) {
  std::vector<std::string> files;
  DIR* dir = opendir(directory.c_str());
  if (dir == nullptr) return files;
  while (dirent* entry = readdir(dir)) {
    std::string name = entry->d_name;
    if (HasPgmExtension(name)) files.push_back(directory + "/" + name);
  }
  closedir(dir);
  std::sort(files.begin(), files.end());
  return files;
}

}  // namespace batchfilter
