// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/graph.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

#include "common/run_progress.hpp"

namespace context_aware_encoding {

struct EncodeSettings {
  std::uint32_t width{};  // frame size, the same for the frames and the policy maps' frame
  std::uint32_t height{};
  bool hevc{true};        // false: H.264
  std::uint32_t qp{28U};  // constant QP of every block whose delta is 0
  std::string output;     // elementary stream to write
  std::string nv12_dump;  // optional raw yuv420p copy of every encoded picture
};

/// @brief Adds the encoding pipeline shared by every use case and connects it to the graph:
///
///   rgb    -> RgbToNv12Op ----------------------------------> VideoEncoderOp.frame
///   policy -> PolicyMapToDeltaQpOp (any grid -> codec blocks) -> VideoEncoderOp.delta_qp
///   VideoEncoderOp.packets -> EncodedStreamWriterOp
///
/// The encoder pairs frames and maps by arrival order, so the policy branch must emit exactly one
/// map per frame, in order (see use_cases/use_case.hpp). Both encoder inputs get a 16-deep
/// lossless connection, enough for a policy branch that runs inference to lag the frames; every
/// other connection is lossless and 2 deep. The encoder runs at constant QP settings.qp with an
/// IDR frame every 30 frames, and tags the stream as 30 fps whatever the replay period.
///
/// @return The tensor outputs (operator name, port name) to bind to CUDA device 0.
std::vector<std::pair<std::string, std::string>> add_encoding_tail(
    holoscan::Graph& graph, const holoscan::Output<holoscan::schema::ImageT>& rgb,
    const holoscan::Output<holoscan::schema::ImageT>& policy, const EncodeSettings& settings,
    std::shared_ptr<RunProgress> progress);

}  // namespace context_aware_encoding
