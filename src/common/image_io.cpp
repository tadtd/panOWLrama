/**
 * @file image_io.cpp
 * @brief Image allocation, loading and saving.
 *
 * Authors: Đỗ Tiến Đạt (23120119)
 * References:
 *   - Code used: stb_image.h v2.30 and stb_image_write.h v1.16 by Sean Barrett (MIT or public domain),
 *     https://github.com/nothings/stb, in third_party/ and called through their public API.
 */

#include "image_io.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>

namespace pan
{
  namespace
  {
    /**
     * @brief Extracts the lower-case file extension of a path.
     *
     * @param path  file path
     * @return      extension with its dot, e.g. ".png"; empty if there is none
     */
    std::string lower_ext(const std::string &path)
    {
      std::string ext = std::filesystem::path(path).extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c)
                     { return static_cast<char>(std::tolower(c)); });
      return ext;
    }

  } // namespace

  /**
   * @brief Allocates a zero-filled 8-bit image.
   *
   * @param w  width in pixels
   * @param h  height in pixels
   * @param c  number of channels
   * @return   the image; data stays empty if any dimension is not positive
   */
  Image make_image(int w, int h, int c)
  {
    Image img;
    img.w = w;
    img.h = h;
    img.c = c;
    if (w > 0 && h > 0 && c > 0)
      img.data.assign(static_cast<size_t>(w) * h * c, 0);
    return img;
  }

  /**
   * @brief Allocates a zero-filled single-channel float image.
   *
   * @param w  width in pixels
   * @param h  height in pixels
   * @return   the image; data stays empty if any dimension is not positive
   */
  ImageF make_imagef(int w, int h)
  {
    ImageF img;
    img.w = w;
    img.h = h;
    if (w > 0 && h > 0)
      img.data.assign(static_cast<size_t>(w) * h, 0.0f);
    return img;
  }

  /**
   * @brief Loads any format stb_image supports, converted to 3-channel RGB.
   *
   * @param path  input file
   * @param out   loaded image (written only on success)
   * @return      false, with a message on stderr, if the file could not be loaded
   */
  bool load_image(const std::string &path, Image &out)
  {
    int w = 0, h = 0, c = 0;
    unsigned char *pixels = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (!pixels)
    {
      std::cerr << "failed to load image: " << path << '\n';
      return false;
    }
    out = make_image(w, h, 3);
    std::copy(pixels, pixels + static_cast<size_t>(w) * h * 3, out.data.begin());
    stbi_image_free(pixels);
    return true;
  }

  /**
   * @brief Saves as JPEG (.jpg/.jpeg, quality 95), BMP (.bmp) or PNG (anything else); creates the folder.
   *
   * @param path  output file; its extension picks the format
   * @param img   image with at least 3 channels
   * @return      false, with a message on stderr, if the image is invalid or the write failed
   */
  bool save_image(const std::string &path, const Image &img)
  {
    if (img.w <= 0 || img.h <= 0 || img.c < 3 || img.data.size() < static_cast<size_t>(img.w) * img.h * img.c)
    {
      std::cerr << "bad image passed to save_image\n";
      return false;
    }
    std::filesystem::path p(path);
    if (p.has_parent_path())
      std::filesystem::create_directories(p.parent_path());
    const std::string ext = lower_ext(path);
    int ok = 0;
    if (ext == ".jpg" || ext == ".jpeg")
    {
      ok = stbi_write_jpg(path.c_str(), img.w, img.h, 3, img.data.data(), 95);
    }
    else if (ext == ".bmp")
    {
      ok = stbi_write_bmp(path.c_str(), img.w, img.h, 3, img.data.data());
    }
    else
    {
      ok = stbi_write_png(path.c_str(), img.w, img.h, 3, img.data.data(), img.w * 3);
    }
    if (!ok)
      std::cerr << "failed to write image: " << path << '\n';
    return ok != 0;
  }

  /**
   * @brief Saves a float image as an 8-bit PNG stretched to the full 0-255 range (for inspection).
   *
   * @param path  output file; the folder is created if missing
   * @param img   image to save
   * @return      false if the image is invalid or the write failed
   */
  bool save_gray(const std::string &path, const ImageF &img)
  {
    if (img.w <= 0 || img.h <= 0 || img.data.size() != static_cast<size_t>(img.w) * img.h)
      return false;
    auto mm = std::minmax_element(img.data.begin(), img.data.end());
    const float lo = *mm.first;
    const float hi = *mm.second;
    const float scale = (hi > lo) ? 255.0f / (hi - lo) : 1.0f;
    std::vector<uint8_t> bytes(img.data.size());
    for (size_t i = 0; i < img.data.size(); ++i)
    {
      const int b = static_cast<int>(std::lround((img.data[i] - lo) * scale));
      bytes[i] = static_cast<uint8_t>(std::clamp(b, 0, 255));
    }
    std::filesystem::path p(path);
    if (p.has_parent_path())
      std::filesystem::create_directories(p.parent_path());
    return stbi_write_png(path.c_str(), img.w, img.h, 1, bytes.data(), img.w) != 0;
  }

  /**
   * @brief Loads both images of a pair; only warns on stderr if their sizes differ.
   *
   * @param left   path of the left image
   * @param right  path of the right image
   * @param A      left image
   * @param B      right image
   * @return       false if either image could not be loaded
   */
  bool load_pair(const std::string &left, const std::string &right, Image &A, Image &B)
  {
    if (!load_image(left, A) || !load_image(right, B))
      return false;
    if (A.w != B.w || A.h != B.h)
    {
      std::cerr << "warning: input sizes differ: " << A.w << "x" << A.h << " vs " << B.w << "x" << B.h << '\n';
    }
    return true;
  }

  /**
   * @brief Computes the largest per-channel difference between two images.
   *
   * @param a  first image
   * @param b  second image
   * @return   largest absolute difference, in [0, 255]; -1 if their sizes differ
   */
  int max_abs_diff(const Image &a, const Image &b)
  {
    if (a.w != b.w || a.h != b.h || a.c != b.c || a.data.size() != b.data.size())
      return -1;
    int m = 0;
    for (size_t i = 0; i < a.data.size(); ++i)
    {
      m = std::max(m, std::abs(static_cast<int>(a.data[i]) - static_cast<int>(b.data[i])));
    }
    return m;
  }

} // namespace pan
