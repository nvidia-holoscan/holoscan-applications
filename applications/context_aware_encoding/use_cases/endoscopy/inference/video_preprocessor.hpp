/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/core/tensor_contract.hpp>

#include "common/video_source/video_stream_replayer.hpp"

namespace context_aware_encoding {

// Input geometry of tool_loc_convlstm.onnx: one 854x480 RGB frame.
inline constexpr std::uint32_t kModelInputWidth = 854U;
inline constexpr std::uint32_t kModelInputHeight = 480U;
inline constexpr std::uint32_t kModelInputChannels = 3U;

struct VideoPreprocessorParams {
  std::uint32_t width{kModelInputWidth};
  std::uint32_t height{kModelInputHeight};
};

HOLOSCAN_PARAM_SCHEMA(
    VideoPreprocessorParams,
    holoscan::param_schema(
        "com.nvidia.holohub.context_aware_encoding.endoscopy.VideoPreprocessorParams", 1),
    holoscan::field<&VideoPreprocessorParams::width>("width").range(1U, kModelInputWidth),
    holoscan::field<&VideoPreprocessorParams::height>("height").range(1U, kModelInputHeight));

inline constexpr DLDataType kFloat32{kDLFloat, 32U, 1U};
// Converts host HWC RGB888 to CUDA NHWC float32. Values remain in [0, 255],
// matching the v4.5 FormatConverter configuration used to train this model.
// The output forwards the input sample's capture time (none when absent).
// start() allocates its staging buffer on the thread's current CUDA device; like
// LstmInferenceOp, the operator assumes a single-GPU process.
class VideoPreprocessorOp final : public holoscan::Operator<VideoPreprocessorParams> {
 public:
  VideoPreprocessorOp() = default;
  ~VideoPreprocessorOp() override;

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  void stop() override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  holoscan::Input<holoscan::schema::ImageT> input;
  holoscan::Output<holoscan::Tensor> output;

 private:
  std::uint8_t* device_rgb_{};
};

}  // namespace context_aware_encoding
