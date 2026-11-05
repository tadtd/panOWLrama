/**
 * @file image_io.h
 * @brief Image allocation, loading and saving (through stb_image / stb_image_write).
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 */

#pragma once

#include "common.h"

#include <string>

namespace pan
{
  // Documented in src/common/image_io.cpp.
  Image make_image(int w, int h, int c = 3);
  ImageF make_imagef(int w, int h);

  bool load_image(const std::string &path, Image &out);
  bool save_image(const std::string &path, const Image &img);
  bool save_gray(const std::string &path, const ImageF &img);
  bool load_pair(const std::string &left, const std::string &right, Image &A, Image &B);
  int max_abs_diff(const Image &a, const Image &b);

} // namespace pan
