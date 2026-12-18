// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "common/encoding_pipeline/encoding_tail.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <holoscan/core/connection_options.hpp>
#include <holoscan/multimedia/policy_map_to_delta_qp_op.hpp>
#include <holoscan/multimedia/video_encoder_op.hpp>

#include "common/encoding_pipeline/rgb_to_nv12.hpp"
#include "common/output/encoded_stream_writer.hpp"

namespace context_aware_encoding {
namespace {

// Operator names in the graph; the first two also bind their outputs to the device.
constexpr std::string_view kNv12Operator = "rgb_to_nv12";
constexpr std::string_view kDeltaQpOperator = "delta_qp_converter";
constexpr std::string_view kEncoderOperator = "video_encoder";
constexpr std::string_view kWriterOperator = "encoded_stream";

// The stream is tagged with the source video's rate, 30 fps, and gets an IDR frame every second.
// --period-ms paces only the replay and never reaches the stream. These equal
// VideoEncoderOpParams' defaults and are stated so the stream does not change if those do.
constexpr std::uint32_t kGopLength = 30U;
constexpr std::uint32_t kFrameRateNumerator = 30U;
constexpr std::uint32_t kFrameRateDenominator = 1U;

}  // namespace

std::vector<std::pair<std::string, std::string>> add_encoding_tail(
    holoscan::Graph& graph, const holoscan::Output<holoscan::schema::ImageT>& rgb,
    const holoscan::Output<holoscan::schema::ImageT>& policy, const EncodeSettings& settings,
    std::shared_ptr<RunProgress> progress) {
  namespace mm = holoscan::multimedia;
  auto nv12 =
      graph.op<RgbToNv12Op>(kNv12Operator, settings.width, settings.height, settings.nv12_dump);
  auto converter = graph.op<mm::PolicyMapToDeltaQpOp>(
      kDeltaQpOperator, settings.hevc ? mm::DeltaQpCodec::kHEVC : mm::DeltaQpCodec::kH264,
      settings.width, settings.height, mm::DeltaQpLayout::kPacked);
  auto encoder = graph.op<mm::VideoEncoderOp>(kEncoderOperator, mm::DeltaQpInput::kMap);
  // Constant quality (the default rate control); the delta-QP map turns adaptive quantization
  // and lookahead off.
  encoder.set_params(mm::VideoEncoderOpParams{
      .codec = settings.hevc ? mm::EncoderCodec::kHEVC : mm::EncoderCodec::kH264,
      .width = settings.width,
      .height = settings.height,
      .target_quality = static_cast<std::uint8_t>(settings.qp),
      .gop_length = kGopLength,
      .frame_rate_numerator = kFrameRateNumerator,
      .frame_rate_denominator = kFrameRateDenominator});
  auto writer =
      graph.op<EncodedStreamWriterOp>(kWriterOperator, std::move(progress), settings.output);

  const holoscan::ConnectionOptions lossless{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 2U};
  // A frame reaches the encoder long before its map when the map goes through inference. Both
  // encoder inputs get a 16-deep lossless connection to absorb that lag; the connection's depth
  // overrides the encoder's default input depth of 1, and RgbToNv12Op's output pool is sized
  // from it.
  const holoscan::ConnectionOptions pairing{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                            .queue_depth = 16U};
  graph.add_flow(rgb, nv12->input, lossless);
  graph.add_flow(nv12->output, encoder->frame, pairing);
  graph.add_flow(policy, converter->policy(), lossless);
  graph.add_flow(converter->delta_qp(), encoder->delta_qp, pairing);
  graph.add_flow(encoder->packets, writer->packets, lossless);
  return {{std::string(kNv12Operator), "output"}, {std::string(kDeltaQpOperator), "delta_qp"}};
}

}  // namespace context_aware_encoding
