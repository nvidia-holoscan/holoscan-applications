// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/core/expected.hpp>
#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/sample.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/logger/logger.hpp>

#include "common/encoding_pipeline/rgb_to_nv12.hpp"

namespace context_aware_encoding {
namespace {

constexpr std::string_view kOperatorName = "RgbToNv12Op";
constexpr DLDataType kByte{kDLUInt, 8U, 1U};
/// Waiting for a free output buffer: up to kAllocateRetries attempts kAllocateRetryInterval apart,
/// about 10 s in all.
constexpr int kAllocateRetries = 5000;
constexpr std::chrono::milliseconds kAllocateRetryInterval{2};

// Every failure is logged and returned with the operator's name in front of its message.
[[nodiscard]] holoscan::unexpected<holoscan::Error> failure(
    const std::string& message, holoscan::ErrorCode code = holoscan::ErrorCode::kFailure) {
  holoscan::Error error{code, std::string(kOperatorName) + ": " + message};
  HOLOSCAN_LOG_ERROR("{}", error.message);
  return holoscan::make_unexpected(std::move(error));
}

// The same for an error an SDK call returned: keeps its code and provenance, says what failed,
// and keeps the SDK's message (or the code's name when the message is empty).
[[nodiscard]] holoscan::unexpected<holoscan::Error> failure(holoscan::Error error,
                                                            std::string_view what) {
  const std::string reason =
      error.message.empty() ? std::string(holoscan::error_code_name(error.code)) : error.message;
  error.message = std::string(kOperatorName) + ": " + std::string(what) + ": " + reason;
  HOLOSCAN_LOG_ERROR("{}", error.message);
  return holoscan::make_unexpected(std::move(error));
}

// The reason in errno, captured right after the failing call.
[[nodiscard]] std::string errno_reason(int error) {
  return error != 0 ? std::generic_category().message(error) : std::string("unknown error");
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
      })
      // VideoEncoderOp.frame requires the encoding NV12 (expects_field); promising it here lets
      // the graph compiler prove that connection instead of admitting it with a
      // PORT_CONTRACT_RELAXED warning. Each emitted frame is checked against the promise.
      .produces_field(holoscan::schema::ImageFields::encoding,
                      {holoscan::schema::ImageEncoding_NV12});
}

holoscan::Contract RgbToNv12Op::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{input});
  return result;
}

void RgbToNv12Op::start() {
  const std::size_t rgb_bytes = std::size_t{width_} * height_ * 3U;
  if (const cudaError_t error = cudaMalloc(&device_rgb_, rgb_bytes); error != cudaSuccess) {
    throw holoscan::RuntimeError(
        holoscan::ErrorCode::kFailure,
        std::string("RgbToNv12Op could not allocate its staging buffer: ") +
            cudaGetErrorString(error));
  }
  if (!dump_path_.empty()) {
    if (const cudaError_t error = cudaMallocHost(&host_nv12_, frame_bytes());
        error != cudaSuccess) {
      throw holoscan::RuntimeError(holoscan::ErrorCode::kResourceExhausted,
                                   std::string("RgbToNv12Op could not allocate its dump buffer: ") +
                                       cudaGetErrorString(error));
    }
    // "x": fail rather than truncate a file that appeared after the command line was checked.
    errno = 0;
    dump_ = std::fopen(dump_path_.c_str(), "wbx");
    if (dump_ == nullptr) {
      const int error = errno;
      throw holoscan::RuntimeError(
          error == EEXIST ? holoscan::ErrorCode::kInvalidArgument : holoscan::ErrorCode::kFailure,
          "RgbToNv12Op cannot create the NV12 dump " + dump_path_ + ": " + errno_reason(error));
    }
  }
}

void RgbToNv12Op::stop() {
  bool closed = true;
  int close_error = 0;
  if (dump_ != nullptr) {
    errno = 0;
    closed = std::fclose(dump_) == 0;
    close_error = errno;
    dump_ = nullptr;
  }
  static_cast<void>(cudaFree(device_rgb_));
  static_cast<void>(cudaFreeHost(host_nv12_));
  device_rgb_ = nullptr;
  host_nv12_ = nullptr;
  if (!closed) {
    throw holoscan::RuntimeError(holoscan::ErrorCode::kFailure,
                                 "RgbToNv12Op cannot finish writing the NV12 dump " + dump_path_ +
                                     ": " + errno_reason(close_error));
  }
}

holoscan::expected<void, holoscan::Error> RgbToNv12Op::compute(
    holoscan::ExecutionContext& context) {
  auto sample = input.receive();
  if (!sample) {
    return failure(std::move(sample).error(), "no input frame");
  }
  // Forwarded, never substituted: VideoEncoderOp requires a capture time on every frame, and a
  // made-up one would pair and stamp the frame as if it had been captured then.
  const holoscan::TimePoint capture = sample->metadata.capture_time();
  if (!capture.valid()) {
    return failure("frame " + std::to_string(sample->metadata.sequence) +
                       " carries no valid capture time, which VideoEncoderOp requires",
                   holoscan::ErrorCode::kInvalidArgument);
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
    return failure(std::move(ready).error(), "the RGB frame did not become ready");
  }

  // Wait, bounded, for a free output buffer. allocate_tensor() never blocks: with no free slot in
  // the output's runtime pool it fails at once with kResourceExhausted, the pool's only code for
  // a full pool (allocate() in src/runtime/runtime_tensor_output_pool.cpp of Holoscan SDK 5.1). A
  // slot returns to the pool only after its consumer has released the frame and the slot's
  // retirement has completed. The compiler sizes the pool from the 16-deep connection to
  // VideoEncoderOp.frame, and the encoder pairs each frame with its map by arrival order, so a
  // frame that arrives before its map keeps its buffer until the map comes. That is why this
  // producer waits: when the map goes through inference (the endoscopy use case), the frames
  // lead their maps, most at startup until the policy branch emits its first map, and the frames
  // waiting for maps can hold every buffer of the pool until the maps catch up. A map can arrive
  // first instead (in the synthetic use case either branch may be the faster), but it waits only
  // for a frame already on its way from the replayer, which feeds both branches through 2-deep
  // blocking connections and so cannot run far ahead of this operator; the application's other
  // pooled outputs feed consumers that release each sample in the activation that receives it.
  // After kAllocateRetries attempts (about 10 s) the activation fails with the pool's error code,
  // which ends the run; tests/common/rgb_to_nv12_graph_test.cpp exercises the wait.
  const std::array<std::int64_t, 1> shape{static_cast<std::int64_t>(frame_bytes())};
  auto allocate_waiting = [&] {
    for (int attempt = 0;; ++attempt) {
      auto attempt_loan =
          output.allocate_tensor(holoscan::TensorLoanRequest{.shape = shape, .dtype = kByte});
      const bool busy =
          !attempt_loan && attempt_loan.error().code == holoscan::ErrorCode::kResourceExhausted;
      if (!busy || attempt >= kAllocateRetries) {
        return attempt_loan;
      }
      std::this_thread::sleep_for(kAllocateRetryInterval);
    }
  };
  auto loan = allocate_waiting();
  if (!loan) {
    return failure(std::move(loan).error(),
                   "cannot allocate an NV12 frame (waited up to 10 s for a free output buffer)");
  }
  auto writer = loan->write(context.cuda_stream());
  if (!writer) {
    return failure(std::move(writer).error(), "cannot write the NV12 frame");
  }
  cudaStream_t stream = context.cuda_stream().get();
  auto* nv12 = static_cast<unsigned char*>(writer->data());
  const std::uint64_t luma_bytes = std::uint64_t{stride()} * height_;
  // cudaMemcpyDefault: the input frame may be in host or device memory.
  if (const cudaError_t staged =
          cudaMemcpyAsync(device_rgb_, rgb.data(), rgb_bytes, cudaMemcpyDefault, stream);
      staged != cudaSuccess) {
    return failure(std::string("could not stage the RGB frame: ") + cudaGetErrorString(staged));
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
  if (dump_ != nullptr) {
    if (const cudaError_t copied =
            cudaMemcpyAsync(host_nv12_, nv12, frame_bytes(), cudaMemcpyDeviceToHost, stream);
        copied != cudaSuccess) {
      return failure(std::string("could not copy the frame for the dump: ") +
                     cudaGetErrorString(copied));
    }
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
    return failure(std::move(committed).error(), "cannot commit the NV12 frame");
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
  const holoscan::EmitOptions emit{.capture_time = capture};
  if (auto emitted = output.emit_tensor(std::move(*loan), descriptor, emit); !emitted) {
    return failure(std::move(emitted).error(), "cannot emit the NV12 frame");
  }
  return {};
}

}  // namespace context_aware_encoding
