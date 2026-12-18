// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include <holoscan/core/expected.hpp>
#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/sample.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/logger/logger.hpp>

#include "common/video_source/video_stream_replayer.hpp"
#include "use_cases/synthetic/synthetic_policy.hpp"

namespace context_aware_encoding {
namespace {

constexpr std::string_view kOperatorName = "SyntheticPolicyOp";
constexpr DLDataType kPolicyU8{kDLUInt, 8U, 1U};

// Every failure is logged and returned with the operator's name in front of its message.
[[nodiscard]] holoscan::unexpected<holoscan::Error> fail(holoscan::ErrorCode code,
                                                         std::string_view message) {
  holoscan::Error error{code, std::string(kOperatorName) + ": " + std::string(message)};
  HOLOSCAN_LOG_ERROR("{}", error.message);
  return holoscan::make_unexpected(std::move(error));
}

// The same for an error an SDK call returned: keeps its code and provenance, says what failed,
// and keeps the SDK's message (or the code's name when the message is empty).
[[nodiscard]] holoscan::unexpected<holoscan::Error> fail(holoscan::Error error,
                                                         std::string_view what) {
  const std::string reason =
      error.message.empty() ? std::string(holoscan::error_code_name(error.code)) : error.message;
  error.message = std::string(kOperatorName) + ": " + std::string(what) + ": " + reason;
  HOLOSCAN_LOG_ERROR("{}", error.message);
  return holoscan::make_unexpected(std::move(error));
}

// One thread per cell.
__global__ void draw_policy(std::uint8_t* policy, std::uint32_t width, std::uint32_t height,
                            std::uint32_t band_width, std::uint64_t frame_id) {
  const std::uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= width * height) return;
  policy[cell] = synthetic_policy(cell / width, cell % width, band_width, frame_id);
}

}  // namespace

void SyntheticPolicyOp::setup(holoscan::OperatorSpec& spec) {
  spec.input(frame, "frame")
      .queue_depth(2U)
      .expects_tensor(holoscan::TensorInputSpec{.representation = kRgbU8Frame});
  spec.output(policy, "policy")
      .produces_tensor(holoscan::TensorOutputSpec{
          .representation =
              holoscan::TensorRepresentation{
                  .memory_kind = holoscan::MemoryKind::kCudaDevice,
                  .dtype = kPolicyU8,
                  .rank = 2U,
                  .strides = holoscan::TensorStridePolicy::kContiguousOnly,
              },
          .bounds =
              holoscan::tensor_bounds(std::uint64_t{config_.grid_width} * config_.grid_height),
          .storage = holoscan::TensorOutputStorage::kRuntimePool,
      })
      .payload_options(holoscan::PayloadOptions{
          .schema = holoscan::schema_identity<holoscan::schema::ImageT>(),
      })
      // Every map is MONO8. No consumer declares expects_field on the encoding today, so the
      // promise proves no connection yet: it has each emitted map checked against it, and a
      // consumer that comes to require MONO8 will be proved at compile time.
      .produces_field(holoscan::schema::ImageFields::encoding,
                      {holoscan::schema::ImageEncoding_MONO8});
}

holoscan::Contract SyntheticPolicyOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{frame});
  return result;
}

holoscan::expected<void, holoscan::Error> SyntheticPolicyOp::compute(
    holoscan::ExecutionContext& context) try {
  auto view = frame.selected_sample();
  if (!view) return fail(std::move(view).error(), "no input frame");
  const auto& metadata = view->sample().metadata;
  const std::uint64_t frame_id = metadata.sequence;
  if (frame_id == 0U) {
    return fail(holoscan::ErrorCode::kInvalidArgument,
                "the frame carries no publication sequence; frame identity is unavailable");
  }
  // The map carries its frame's capture time, never a substitute: VideoEncoderOp requires one on
  // every frame and map it pairs.
  const holoscan::TimePoint capture_time = metadata.capture_time();
  if (!capture_time.valid()) {
    return fail(holoscan::ErrorCode::kInvalidArgument,
                "frame " + std::to_string(frame_id) +
                    " carries no valid capture time; every policy map must carry its frame's");
  }

  const std::string at_frame = " at frame " + std::to_string(frame_id);
  const std::array<std::int64_t, 2> shape{config_.grid_height, config_.grid_width};
  auto loan =
      policy.allocate_tensor(holoscan::TensorLoanRequest{.shape = shape, .dtype = kPolicyU8});
  if (!loan) return fail(std::move(loan).error(), "cannot allocate the policy map" + at_frame);
  auto writer = loan->write(context.cuda_stream());
  if (!writer) return fail(std::move(writer).error(), "cannot write the policy map" + at_frame);
  constexpr std::uint32_t kThreads = 256U;
  const std::uint32_t cells = config_.grid_width * config_.grid_height;
  draw_policy<<<(cells + kThreads - 1U) / kThreads, kThreads, 0, context.cuda_stream().get()>>>(
      writer->data_as<std::uint8_t>(), config_.grid_width, config_.grid_height, config_.band_width,
      frame_id);
  if (const cudaError_t error = cudaGetLastError(); error != cudaSuccess) {
    return fail(holoscan::ErrorCode::kFailure,
                "policy kernel launch failed" + at_frame + ": " + cudaGetErrorString(error));
  }
  auto committed = std::move(*writer).commit();
  if (!committed) {
    return fail(std::move(committed).error(), "cannot commit the policy map" + at_frame);
  }

  holoscan::schema::ImageT image;
  image.width = static_cast<std::int32_t>(config_.grid_width);
  image.height = static_cast<std::int32_t>(config_.grid_height);
  image.encoding = holoscan::schema::ImageEncoding_MONO8;
  image.header = std::make_shared<holoscan::schema::HeaderT>();
  image.header->capture_timestamp_ns = capture_time.timestamp_ns;
  const holoscan::EmitOptions emit{.capture_time = capture_time, .frame_id = frame_id};
  if (auto emitted = policy.emit_tensor(std::move(*loan), image, emit); !emitted) {
    return fail(std::move(emitted).error(), "cannot emit the policy map" + at_frame);
  }
  return {};
} catch (const std::exception& exception) {
  return fail(holoscan::ErrorCode::kFailure, exception.what());
}

}  // namespace context_aware_encoding
