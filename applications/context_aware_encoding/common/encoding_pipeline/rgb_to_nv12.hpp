// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

namespace context_aware_encoding {

/// @brief Converts packed 8-bit RGB frames to 8-bit NV12 in CUDA device memory.
///
/// The input is an ImageT RGB8 frame, HWC, in host or device memory. Each output frame is one
/// device allocation: the luma plane, each row padded to kRowAlignment bytes, followed directly by
/// the interleaved CbCr plane at the same row pitch, described by the output's plane layouts.
/// Conversion is BT.709 limited range; each chroma sample is the mean of its 2x2 pixels. One
/// output frame per input frame, in order, with the input's capture time forwarded; a frame
/// without a valid capture time fails the activation, because VideoEncoderOp requires one and
/// none is substituted. The output promises the encoding NV12 to the graph compiler.
///
/// Every failure in compute() is logged and returned with a message that starts with
/// "RgbToNv12Op: ".
///
/// With a dump path, every converted frame is also appended to that file as planar I420
/// (yuv420p) without padding.
class RgbToNv12Op final : public holoscan::Operator<> {
 public:
  static constexpr std::uint32_t kRowAlignment = 256U;

  RgbToNv12Op(std::uint32_t width, std::uint32_t height, std::string dump_path = {});

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  void stop() override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  /// Packed 8-bit RGB frames.
  holoscan::Input<holoscan::schema::ImageT> input;
  /// NV12 frames in CUDA device memory.
  holoscan::Output<holoscan::schema::ImageT> output;

 private:
  [[nodiscard]] std::uint32_t stride() const noexcept {
    return (width_ + kRowAlignment - 1U) / kRowAlignment * kRowAlignment;
  }
  [[nodiscard]] std::uint64_t frame_bytes() const noexcept {
    return std::uint64_t{stride()} * height_ + std::uint64_t{stride()} * ((height_ + 1U) / 2U);
  }

  std::uint32_t width_;
  std::uint32_t height_;
  std::string dump_path_;
  std::FILE* dump_ = nullptr;
  void* device_rgb_ = nullptr;  // staging copy of the RGB frame on the device
  void* host_nv12_ = nullptr;   // pinned copy of the NV12 frame, for the dump
};

}  // namespace context_aware_encoding
