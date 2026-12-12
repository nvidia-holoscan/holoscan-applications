// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>

#include "rgb_to_nv12.hpp"

namespace endoscopy_tool_tracking {
namespace {

constexpr DLDataType kByte{kDLUInt, 8U, 1U};
/// Up to 10 s (5000 x 2 ms) waiting for a free output slot before giving up.
constexpr int kAllocateRetries = 5000;

[[nodiscard]] holoscan::unexpected<holoscan::Error> failure(const std::string& message) {
  return holoscan::make_unexpected(
      holoscan::Error{holoscan::ErrorCode::kFailure, "RgbToNv12Op: " + message});
}

__device__ unsigned char to_byte(float value) {
  return static_cast<unsigned char>(fminf(fmaxf(value + 0.5F, 0.0F), 255.0F));
}

/// One thread per 2x2 pixel block: four luma samples and the block's one CbCr pair.
/// BT.709 limited range: Y = 16 + 219 * Y', Cb/Cr = 128 + 224 * (B'-Y')/1.8556, (R'-Y')/1.5748.
__global__ void rgb_to_nv12_kernel(const unsigned char* rgb, int width, int height,
                                   unsigned char* luma, unsigned char* chroma, int stride) {
  const int bx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int by = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (bx >= (width + 1) / 2 || by >= (height + 1) / 2) {
    return;
  }
  float cb = 0.0F;
  float cr = 0.0F;
  int samples = 0;
  for (int dy = 0; dy < 2; ++dy) {
    for (int dx = 0; dx < 2; ++dx) {
      const int x = 2 * bx + dx;
      const int y = 2 * by + dy;
      if (x >= width || y >= height) {
        continue;
      }
      const unsigned char* p = rgb + (static_cast<std::int64_t>(y) * width + x) * 3;
      const float r = p[0];
      const float g = p[1];
      const float b = p[2];
      const float y_full = 0.2126F * r + 0.7152F * g + 0.0722F * b;
      luma[static_cast<std::int64_t>(y) * stride + x] = to_byte(16.0F + y_full * (219.0F / 255.0F));
      cb += (b - y_full) / 1.8556F;
      cr += (r - y_full) / 1.5748F;
      ++samples;
    }
  }
  unsigned char* uv = chroma + static_cast<std::int64_t>(by) * stride + 2 * bx;
  uv[0] = to_byte(128.0F + cb / samples * (224.0F / 255.0F));
  uv[1] = to_byte(128.0F + cr / samples * (224.0F / 255.0F));
}

}  // namespace

RgbToNv12Op::RgbToNv12Op(std::uint32_t width, std::uint32_t height, std::string dump_path)
    : width_(width), height_(height), dump_path_(std::move(dump_path)) {}

void RgbToNv12Op::setup(holoscan::OperatorSpec& spec) {
  spec.input(input, "input").queue_depth(2U);
  spec.output(output, "output")
      .produces_tensor(holoscan::TensorOutputSpec{
          .representation = {.memory_kind = holoscan::MemoryKind::kCudaDevice,
                             .dtype = kByte,
                             .rank = 1U},
          .bounds = holoscan::tensor_bounds(frame_bytes()),
          .storage = holoscan::TensorOutputStorage::kRuntimePool,
      })
      .payload_options(holoscan::PayloadOptions{
          .schema = holoscan::schema_identity<holoscan::schema::ImageT>(),
      });
}

holoscan::Contract RgbToNv12Op::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{input});
  return result;
}

void RgbToNv12Op::start() {
  const std::size_t rgb_bytes = std::size_t{width_} * height_ * 3U;
  if (cudaMalloc(&device_rgb_, rgb_bytes) != cudaSuccess) {
    throw holoscan::RuntimeError(holoscan::ErrorCode::kFailure,
                                 "RgbToNv12Op could not allocate its staging buffer");
  }
  if (!dump_path_.empty()) {
    if (cudaMallocHost(&host_nv12_, frame_bytes()) != cudaSuccess) {
      throw holoscan::RuntimeError(holoscan::ErrorCode::kResourceExhausted,
                                   "RgbToNv12Op could not allocate its dump buffer");
    }
    // "x": fail rather than truncate an existing file.
    dump_ = std::fopen(dump_path_.c_str(), "wbx");
    if (dump_ == nullptr) {
      throw holoscan::RuntimeError(
          holoscan::ErrorCode::kInvalidArgument,
          "RgbToNv12Op cannot create the NV12 dump " + dump_path_ + " (it must not exist yet)");
    }
  }
}

void RgbToNv12Op::stop() {
  bool closed = true;
  if (dump_ != nullptr) {
    closed = std::fclose(dump_) == 0;
    dump_ = nullptr;
  }
  static_cast<void>(cudaFree(device_rgb_));
  static_cast<void>(cudaFreeHost(host_nv12_));
  device_rgb_ = nullptr;
  host_nv12_ = nullptr;
  if (!closed) {
    throw holoscan::RuntimeError(holoscan::ErrorCode::kFailure,
                                 "RgbToNv12Op cannot finish writing the NV12 dump " + dump_path_);
  }
}

holoscan::expected<void, holoscan::Error> RgbToNv12Op::compute(
    holoscan::ExecutionContext& context) {
  auto sample = input.receive();
  if (!sample) {
    return holoscan::make_unexpected(std::move(sample).error());
  }
  const holoscan::schema::ImageT& image = sample->data;
  if (image.encoding != holoscan::schema::ImageEncoding_RGB8 || !image.data ||
      image.width != static_cast<std::int32_t>(width_) ||
      image.height != static_cast<std::int32_t>(height_)) {
    return failure("expects " + std::to_string(width_) + "x" + std::to_string(height_) +
                   " RGB8 frames");
  }
  const holoscan::Tensor& rgb = *image.data;
  const std::size_t rgb_bytes = std::size_t{width_} * height_ * 3U;
  if (!rgb.is_contiguous() || rgb.data() == nullptr ||
      static_cast<std::size_t>(rgb.nbytes()) != rgb_bytes) {
    return failure("the RGB frame must be one contiguous HWC tensor");
  }
  if (auto ready = rgb.synchronize_for_host(); !ready) {
    return holoscan::make_unexpected(std::move(ready).error());
  }

  // Every output buffer can be in use for a moment while a consumer holds earlier frames.
  // Allocation then fails with kResourceExhausted (no free buffer in the pool) or kBackpressured
  // instead of waiting, so wait here, bounded, for a buffer to be released.
  const std::array<std::int64_t, 1> shape{static_cast<std::int64_t>(frame_bytes())};
  auto allocate_waiting = [&] {
    for (int attempt = 0;; ++attempt) {
      auto attempt_loan =
          output.allocate_tensor(holoscan::TensorLoanRequest{.shape = shape, .dtype = kByte});
      const bool busy =
          !attempt_loan && (attempt_loan.error().code == holoscan::ErrorCode::kResourceExhausted ||
                            attempt_loan.error().code == holoscan::ErrorCode::kBackpressured);
      if (!busy || attempt >= kAllocateRetries) {
        return attempt_loan;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds{2});
    }
  };
  auto loan = allocate_waiting();
  if (!loan) {
    return holoscan::make_unexpected(std::move(loan).error());
  }
  auto writer = loan->write(context.cuda_stream());
  if (!writer) {
    return holoscan::make_unexpected(std::move(writer).error());
  }
  cudaStream_t stream = context.cuda_stream().get();
  auto* nv12 = static_cast<unsigned char*>(writer->data());
  const std::uint64_t luma_bytes = std::uint64_t{stride()} * height_;
  // cudaMemcpyDefault: the input frame may be in host or device memory.
  if (cudaMemcpyAsync(device_rgb_, rgb.data(), rgb_bytes, cudaMemcpyDefault, stream) !=
      cudaSuccess) {
    return failure("could not stage the RGB frame");
  }
  const dim3 threads(32U, 8U);
  const dim3 blocks(((width_ + 1U) / 2U + threads.x - 1U) / threads.x,
                    ((height_ + 1U) / 2U + threads.y - 1U) / threads.y);
  rgb_to_nv12_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<const unsigned char*>(device_rgb_), static_cast<int>(width_),
      static_cast<int>(height_), nv12, nv12 + luma_bytes, static_cast<int>(stride()));
  if (const cudaError_t launched = cudaGetLastError(); launched != cudaSuccess) {
    return failure(std::string("kernel launch failed: ") + cudaGetErrorString(launched));
  }
  if (dump_ != nullptr && cudaMemcpyAsync(host_nv12_, nv12, frame_bytes(), cudaMemcpyDeviceToHost,
                                          stream) != cudaSuccess) {
    return failure("could not copy the frame for the dump");
  }
  // The input frame is host memory the runtime may recycle once compute() returns, and the copy
  // above reads it asynchronously; wait here so it is never read after it is released.
  if (const cudaError_t synced = cudaStreamSynchronize(stream); synced != cudaSuccess) {
    return failure(std::string("conversion failed: ") + cudaGetErrorString(synced));
  }
  if (dump_ != nullptr) {
    // Planar I420 without padding: Y rows, then U, then V.
    const auto* frame = static_cast<const unsigned char*>(host_nv12_);
    bool written = true;
    for (std::uint32_t y = 0; y < height_; ++y) {
      written =
          written && std::fwrite(frame + std::size_t{y} * stride(), 1U, width_, dump_) == width_;
    }
    const std::uint32_t chroma_width = (width_ + 1U) / 2U;
    std::vector<unsigned char> u(std::size_t{chroma_width} * ((height_ + 1U) / 2U));
    std::vector<unsigned char> v(u.size());
    for (std::uint32_t y = 0; y < (height_ + 1U) / 2U; ++y) {
      const unsigned char* row = frame + luma_bytes + std::size_t{y} * stride();
      for (std::uint32_t x = 0; x < chroma_width; ++x) {
        u[std::size_t{y} * chroma_width + x] = row[2U * x];
        v[std::size_t{y} * chroma_width + x] = row[2U * x + 1U];
      }
    }
    written = written && std::fwrite(u.data(), 1U, u.size(), dump_) == u.size() &&
              std::fwrite(v.data(), 1U, v.size(), dump_) == v.size();
    if (!written) {
      return failure("cannot write the NV12 dump " + dump_path_);
    }
  }
  auto committed = std::move(*writer).commit();
  if (!committed) {
    return holoscan::make_unexpected(std::move(committed).error());
  }

  holoscan::schema::ImageT descriptor{};
  descriptor.width = static_cast<std::int32_t>(width_);
  descriptor.height = static_cast<std::int32_t>(height_);
  descriptor.encoding = holoscan::schema::ImageEncoding_NV12;
  descriptor.color_space = holoscan::schema::ColorSpace_REC709;
  descriptor.significant_bits = 8U;
  descriptor.plane_layouts.emplace_back(0U, stride(), luma_bytes);
  descriptor.plane_layouts.emplace_back(luma_bytes, stride(),
                                        std::uint64_t{stride()} * ((height_ + 1U) / 2U));
  const holoscan::TimePoint capture = sample->metadata.capture_time();
  return output.emit_tensor(
      std::move(*loan), descriptor,
      holoscan::EmitOptions{.capture_time = capture.valid() ? capture : context.activation_time()});
}

}  // namespace endoscopy_tool_tracking
