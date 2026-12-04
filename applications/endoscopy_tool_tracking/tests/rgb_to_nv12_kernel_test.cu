// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Compile this translation unit instead of rgb_to_nv12.cu so the regression exercises the exact
// application kernel without a test-only API.
#include "../cpp/rgb_to_nv12.cu"  // NOLINT(build/include)

namespace endo = endoscopy_tool_tracking;

namespace {

void check(cudaError_t error) {
  if (error != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(error));
  }
}

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::uint8_t to_byte_host(float value) {
  const float clamped =
      value + 0.5F < 0.0F ? 0.0F : (value + 0.5F > 255.0F ? 255.0F : value + 0.5F);
  return static_cast<std::uint8_t>(clamped);
}

struct Nv12 {
  std::vector<std::uint8_t> luma;    // width x height
  std::vector<std::uint8_t> chroma;  // ceil(width/2) x ceil(height/2) CbCr pairs
};

/// Host reference: BT.709 limited range, chroma the mean of each 2x2 block's available pixels.
Nv12 reference(const std::vector<std::uint8_t>& rgb, int width, int height) {
  const int cw = (width + 1) / 2;
  const int ch = (height + 1) / 2;
  Nv12 out{std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height),
           std::vector<std::uint8_t>(static_cast<std::size_t>(cw) * ch * 2U)};
  for (int by = 0; by < ch; ++by) {
    for (int bx = 0; bx < cw; ++bx) {
      double cb = 0.0;
      double cr = 0.0;
      int samples = 0;
      for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
          const int x = 2 * bx + dx;
          const int y = 2 * by + dy;
          if (x >= width || y >= height) {
            continue;
          }
          const std::uint8_t* p = &rgb[(static_cast<std::size_t>(y) * width + x) * 3U];
          const double y_full = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
          out.luma[static_cast<std::size_t>(y) * width + x] =
              to_byte_host(static_cast<float>(16.0 + y_full * (219.0 / 255.0)));
          cb += (p[2] - y_full) / 1.8556;
          cr += (p[0] - y_full) / 1.5748;
          ++samples;
        }
      }
      std::uint8_t* uv = &out.chroma[(static_cast<std::size_t>(by) * cw + bx) * 2U];
      uv[0] = to_byte_host(static_cast<float>(128.0 + cb / samples * (224.0 / 255.0)));
      uv[1] = to_byte_host(static_cast<float>(128.0 + cr / samples * (224.0 / 255.0)));
    }
  }
  return out;
}

/// Runs the application kernel on `rgb` with rows `stride` bytes apart and returns the unpadded
/// planes. Padding bytes start as 0xA5 and must be left untouched.
Nv12 convert(const std::vector<std::uint8_t>& rgb, int width, int height, int stride) {
  const int cw = (width + 1) / 2;
  const int ch = (height + 1) / 2;
  const std::size_t luma_bytes = static_cast<std::size_t>(stride) * height;
  const std::size_t total = luma_bytes + static_cast<std::size_t>(stride) * ch;
  void* d_rgb = nullptr;
  void* d_nv12 = nullptr;
  check(cudaMalloc(&d_rgb, rgb.size()));
  check(cudaMalloc(&d_nv12, total));
  check(cudaMemcpy(d_rgb, rgb.data(), rgb.size(), cudaMemcpyHostToDevice));
  check(cudaMemset(d_nv12, 0xA5, total));
  const dim3 threads(32U, 8U);
  const dim3 blocks((static_cast<unsigned>(cw) + threads.x - 1U) / threads.x,
                    (static_cast<unsigned>(ch) + threads.y - 1U) / threads.y);
  auto* nv12 = static_cast<unsigned char*>(d_nv12);
  endo::rgb_to_nv12_kernel<<<blocks, threads>>>(static_cast<const unsigned char*>(d_rgb), width,
                                                height, nv12, nv12 + luma_bytes, stride);
  check(cudaGetLastError());
  std::vector<std::uint8_t> frame(total);
  check(cudaMemcpy(frame.data(), d_nv12, total, cudaMemcpyDeviceToHost));
  check(cudaFree(d_rgb));
  check(cudaFree(d_nv12));

  Nv12 out{std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height),
           std::vector<std::uint8_t>(static_cast<std::size_t>(cw) * ch * 2U)};
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < stride; ++x) {
      const std::uint8_t value = frame[static_cast<std::size_t>(y) * stride + x];
      if (x < width) {
        out.luma[static_cast<std::size_t>(y) * width + x] = value;
      } else {
        require(value == 0xA5U, "the kernel wrote luma row padding");
      }
    }
  }
  for (int y = 0; y < ch; ++y) {
    for (int x = 0; x < stride; ++x) {
      const std::uint8_t value = frame[luma_bytes + static_cast<std::size_t>(y) * stride + x];
      if (x < 2 * cw) {
        out.chroma[static_cast<std::size_t>(y) * cw * 2U + x] = value;
      } else {
        require(value == 0xA5U, "the kernel wrote chroma row padding");
      }
    }
  }
  return out;
}

/// Every sample within 1 of the reference (float vs double rounding), and almost all exact.
void compare(const std::vector<std::uint8_t>& got, const std::vector<std::uint8_t>& want,
             const std::string& what) {
  std::size_t exact = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const int diff = std::abs(static_cast<int>(got[i]) - static_cast<int>(want[i]));
    require(diff <= 1, what + " sample " + std::to_string(i) + " is " + std::to_string(got[i]) +
                           ", reference " + std::to_string(want[i]));
    exact += diff == 0 ? 1U : 0U;
  }
  require(exact * 1000U >= got.size() * 999U, what + ": too many samples off by one");
}

void test_random(int width, int height) {
  std::mt19937 random(static_cast<unsigned>(width * 7919 + height));
  std::uniform_int_distribution<int> byte(0, 255);
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(width) * height * 3U);
  for (auto& value : rgb) {
    value = static_cast<std::uint8_t>(byte(random));
  }
  const int stride =
      static_cast<int>((static_cast<unsigned>(width) + endo::RgbToNv12Op::kRowAlignment - 1U) /
                       endo::RgbToNv12Op::kRowAlignment * endo::RgbToNv12Op::kRowAlignment);
  const Nv12 got = convert(rgb, width, height, stride);
  const Nv12 want = reference(rgb, width, height);
  const std::string size = std::to_string(width) + "x" + std::to_string(height);
  compare(got.luma, want.luma, size + " luma");
  compare(got.chroma, want.chroma, size + " chroma");
}

/// Known BT.709 limited-range values: white, black, mid grey, and the primaries.
void test_known_colors() {
  struct Case {
    std::uint8_t r, g, b, y, cb, cr;
  };
  const Case cases[] = {{255, 255, 255, 235, 128, 128}, {0, 0, 0, 16, 128, 128},
                        {128, 128, 128, 126, 128, 128}, {255, 0, 0, 63, 102, 240},
                        {0, 255, 0, 173, 42, 26},       {0, 0, 255, 32, 240, 118}};
  for (const Case& c : cases) {
    const std::vector<std::uint8_t> rgb = {c.r, c.g, c.b, c.r, c.g, c.b,
                                           c.r, c.g, c.b, c.r, c.g, c.b};
    const Nv12 got = convert(rgb, 2, 2, 256);
    const std::string name =
        "rgb(" + std::to_string(c.r) + "," + std::to_string(c.g) + "," + std::to_string(c.b) + ")";
    for (std::uint8_t luma : got.luma) {
      require(std::abs(luma - c.y) <= 1, name + " luma " + std::to_string(luma));
    }
    require(std::abs(got.chroma[0] - c.cb) <= 1, name + " Cb " + std::to_string(got.chroma[0]));
    require(std::abs(got.chroma[1] - c.cr) <= 1, name + " Cr " + std::to_string(got.chroma[1]));
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cout << "no CUDA device; skipped\n";
    return 77;  // CTest SKIP_RETURN_CODE
  }
  try {
    test_known_colors();
    // The application size, odd sizes (a last chroma block with fewer pixels), and the smallest.
    for (const auto& [width, height] :
         {std::pair{854, 480}, std::pair{37, 23}, std::pair{2, 2}, std::pair{1, 1}}) {
      test_random(width, height);
    }
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "RGB to NV12 kernel matches the BT.709 limited-range reference\n";
  return 0;
}
