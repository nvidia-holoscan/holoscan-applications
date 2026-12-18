/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <utility>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/expected_macros.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/sample.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

namespace context_aware_encoding {

// Holoscan 5.x replacement for the 4.x GXF VideoStreamReplayerOp.
// Emits HWC uint8 RGB frames read from one contiguous `{basename}.rgb` stream, or deterministic
// synthetic frames. The stream is opened once and read sequentially with bounded memory, avoiding
// tens of thousands of opens/inodes during long surgical-video runs.
struct VideoStreamReplayerParams {
  std::string directory{"."};
  std::string basename{"surgical_video"};
  std::uint32_t width{854U};
  std::uint32_t height{480U};
  std::uint32_t channels{3U};
  std::uint32_t count{0U};       // finite playback; 0 means all contiguous-file frames once
  std::uint32_t period_ms{33U};  // Approximate sample-video rate (30 FPS).
  bool synthetic{false};         // true: ignore on-disk frames and synthesize
  bool repeat{false};            // loop the contiguous stream until count is reached
};

HOLOSCAN_PARAM_SCHEMA(
    VideoStreamReplayerParams,
    holoscan::param_schema(
        "com.nvidia.applications.context_aware_encoding.VideoStreamReplayerParams", 1),
    holoscan::field<&VideoStreamReplayerParams::directory>("directory")
        .description("Directory containing the contiguous {basename}.rgb stream."),
    holoscan::field<&VideoStreamReplayerParams::basename>("basename")
        .description("Contiguous RGB filename stem."),
    holoscan::field<&VideoStreamReplayerParams::width>("width")
        .description("Frame width in pixels.")
        .range(1U, 854U),
    holoscan::field<&VideoStreamReplayerParams::height>("height")
        .description("Frame height in pixels.")
        .range(1U, 480U),
    holoscan::field<&VideoStreamReplayerParams::channels>("channels")
        .description("Channel count (RGB=3).")
        .allowed_values({3U}),
    holoscan::field<&VideoStreamReplayerParams::count>("count").description(
        "Frames to emit; zero means all frames in a contiguous file once."),
    holoscan::field<&VideoStreamReplayerParams::period_ms>("period_ms")
        .description("Source clock period in milliseconds.")
        .range(1U, 1000U),
    holoscan::field<&VideoStreamReplayerParams::synthetic>("synthetic")
        .description("When true, synthesize deterministic frames instead of reading files."),
    holoscan::field<&VideoStreamReplayerParams::repeat>("repeat").description(
        "Loop a contiguous input stream until count frames have been emitted."));

static_assert(holoscan::param_schema_availability<VideoStreamReplayerParams>() ==
                  holoscan::ParamSchemaAvailability::kDeclared,
              "VideoStreamReplayerParams schema must be declared in this namespace");

inline constexpr DLDataType kRgbU8{kDLUInt, 8U, 1U};
inline constexpr holoscan::TensorRepresentation kRgbU8Frame{
    .memory_kind = holoscan::MemoryKind::kHost,
    .dtype = kRgbU8,
    .rank = 3U,
    .strides = holoscan::TensorStridePolicy::kContiguousOnly,
};

// Errors name the parameters (count, repeat, synthetic), not command-line options, so the operator
// stays reusable outside this application's command line.
class VideoStreamReplayerOp final : public holoscan::Operator<VideoStreamReplayerParams> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    // A parameter update cannot change a sealed port's allocation contract.
    // Bound the pool by the declared dimension limits; loans use the selected shape.
    constexpr std::uint64_t bytes = 854U * 480U * 3U;
    spec.output(output, "output")
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = kRgbU8Frame,
            .bounds = holoscan::tensor_bounds(bytes),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        })
        .payload_options(holoscan::PayloadOptions{
            .schema = holoscan::schema_identity<holoscan::schema::ImageT>(),
        });
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    const auto& p = params();
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{
        .period = std::chrono::milliseconds{static_cast<std::int64_t>(p.period_ms)}});
    return result;
  }

  void start() override {
    const auto& p = params();
    emitted_ = 0U;
    contiguous_frames_ = 0U;
    effective_count_ = p.count;
    contiguous_.close();
    path_.clear();

    if (p.synthetic) {
      if (effective_count_ == 0U) {
        throw holoscan::RuntimeError{holoscan::ErrorCode::kInvalidArgument,
                                     "synthetic playback requires count > 0"};
      }
      return;
    }

    const std::uint64_t frame_bytes = static_cast<std::uint64_t>(p.width) * p.height * p.channels;
    path_ = std::filesystem::path(p.directory) / (p.basename + ".rgb");
    std::error_code ec;
    const std::uint64_t file_bytes = std::filesystem::file_size(path_, ec);
    if (ec) {
      throw holoscan::RuntimeError{
          holoscan::ErrorCode::kInvalidArgument,
          "cannot read contiguous RGB stream " + path_.string() + ": " + ec.message()};
    }
    if (frame_bytes == 0U || file_bytes == 0U || file_bytes % frame_bytes != 0U) {
      throw holoscan::RuntimeError{
          holoscan::ErrorCode::kInvalidArgument,
          "contiguous RGB stream " + path_.string() + " is not a positive whole number of frames"};
    }
    contiguous_frames_ = file_bytes / frame_bytes;
    if (contiguous_frames_ > std::numeric_limits<std::uint32_t>::max()) {
      throw holoscan::RuntimeError{
          holoscan::ErrorCode::kInvalidArgument,
          "contiguous RGB stream " + path_.string() + " contains too many frames"};
    }
    if (effective_count_ == 0U) {
      effective_count_ = static_cast<std::uint32_t>(contiguous_frames_);
    } else if (!p.repeat && effective_count_ > contiguous_frames_) {
      throw holoscan::RuntimeError{holoscan::ErrorCode::kInvalidArgument,
                                   "count exceeds the length of contiguous RGB stream " +
                                       path_.string() + " and repeat is false"};
    }
    contiguous_.open(path_, std::ios::binary);
    if (!contiguous_) {
      throw holoscan::RuntimeError{holoscan::ErrorCode::kNotFound,
                                   "failed to open contiguous RGB stream " + path_.string()};
    }
  }

  void stop() override { contiguous_.close(); }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    const auto& params = context.params<VideoStreamReplayerParams>();
    if (emitted_ >= effective_count_) {
      return {};
    }

    const std::array<std::int64_t, 3> shape{
        static_cast<std::int64_t>(params.height),
        static_cast<std::int64_t>(params.width),
        static_cast<std::int64_t>(params.channels),
    };
    const std::size_t nbytes = static_cast<std::size_t>(shape[0] * shape[1] * shape[2]);

    auto loan =
        output.allocate_tensor(holoscan::TensorLoanRequest{.shape = shape, .dtype = kRgbU8});
    if (!loan) {
      return holoscan::make_unexpected(std::move(loan).error());
    }

    const std::uint32_t frame_index = emitted_;  // 0-based; the emitted frame is frame_index + 1
    auto fill = [&](const holoscan::TensorOutputWriteGuard& writer)
        -> holoscan::expected<void, holoscan::Error> {
      auto* data = writer.data_as<std::uint8_t>();
      if (data == nullptr || writer.byte_size() != nbytes) {
        return holoscan::make_unexpected(holoscan::Error{
            holoscan::ErrorCode::kFailure,
            "output tensor of frame " + std::to_string(frame_index + 1U) + " holds " +
                std::to_string(writer.byte_size()) + " bytes, expected " + std::to_string(nbytes)});
      }
      if (params.synthetic) {
        fill_synthetic(data, nbytes, frame_index);
      } else {
        HOLOSCAN_TRY(read_raw_frame(data, nbytes, frame_index));
      }
      return {};
    };

    auto committed = loan->write_host_and_commit(fill);
    if (!committed) {
      return holoscan::make_unexpected(std::move(committed).error());
    }

    ++emitted_;
    holoscan::schema::ImageT image;
    image.width = static_cast<std::int32_t>(params.width);
    image.height = static_cast<std::int32_t>(params.height);
    image.encoding = holoscan::schema::ImageEncoding_RGB8;
    // The replayer is the source: the activation time on the graph's clock is the capture time.
    return output.emit_tensor(std::move(*loan), image,
                              holoscan::EmitOptions{.capture_time = context.activation_time()});
  }

  holoscan::Output<holoscan::schema::ImageT> output;

 private:
  static void fill_synthetic(std::uint8_t* data, std::size_t nbytes, std::uint32_t frame_index) {
    // Deterministic pattern: byte i of the interleaved RGB buffer is (i + 17 * frame_index) mod
    // 256, a byte ramp that shifts every frame; then the first 4 bytes hold frame_index, little
    // endian, so recordings are distinct.
    for (std::size_t i = 0; i < nbytes; ++i) {
      data[i] = static_cast<std::uint8_t>((i + frame_index * 17U) & 0xFFU);
    }
    if (nbytes >= 4U) {
      data[0] = static_cast<std::uint8_t>(frame_index & 0xFFU);
      data[1] = static_cast<std::uint8_t>((frame_index >> 8) & 0xFFU);
      data[2] = static_cast<std::uint8_t>((frame_index >> 16) & 0xFFU);
      data[3] = static_cast<std::uint8_t>((frame_index >> 24) & 0xFFU);
    }
  }

  holoscan::expected<void, holoscan::Error> read_raw_frame(std::uint8_t* data, std::size_t nbytes,
                                                           std::uint32_t frame_index) {
    if (!contiguous_.is_open()) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kNotFound, "RGB stream is not open"});
    }
    const std::uint64_t source_frame = frame_index % contiguous_frames_;
    if (source_frame == 0U && frame_index != 0U) {
      contiguous_.clear();
      contiguous_.seekg(0, std::ios::beg);
    }
    contiguous_.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(nbytes));
    if (static_cast<std::size_t>(contiguous_.gcount()) != nbytes) {
      return holoscan::make_unexpected(holoscan::Error{
          holoscan::ErrorCode::kFailure,
          "short read from " + path_.string() + " at frame " + std::to_string(frame_index + 1U) +
              " (source frame " + std::to_string(source_frame + 1U) + "): " +
              std::to_string(contiguous_.gcount()) + " of " + std::to_string(nbytes) + " bytes"});
    }
    return {};
  }

  std::uint32_t emitted_{};
  std::uint32_t effective_count_{};
  std::uint64_t contiguous_frames_{};
  std::filesystem::path path_;
  std::ifstream contiguous_;
};

}  // namespace context_aware_encoding
