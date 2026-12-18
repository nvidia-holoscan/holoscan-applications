// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Synthetic use case: a model-free policy producer for data-free runs and CI.
//
// For every frame it draws diagonal bands that cycle through all five policies and move by one
// band per frame, so every policy and every delta-QP value reaches the encoder. It reads no pixel
// data and needs no model, which makes it the reference implementation of the use-case contract
// in use_cases/use_case.hpp.

#include <cstdint>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

#include "use_cases/synthetic/synthetic_policy_config.hpp"

namespace context_aware_encoding {

/// @brief Emits one synthetic policy map per input frame, in CUDA device memory.
///
/// The input frame's pixels are never read; it only paces the output and supplies the frame's
/// publication sequence (the map's frame_id) and capture time, forwarded as the sample's capture
/// time and the header's capture_timestamp_ns. A frame without a valid capture time fails the
/// activation, because VideoEncoderOp requires one on every map and none is substituted.
///
/// Every failure is logged and returned with a message that starts with "SyntheticPolicyOp: ".
class SyntheticPolicyOp final : public holoscan::Operator<> {
 public:
  explicit SyntheticPolicyOp(SyntheticPolicyConfig config) : config_(config) {}

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  holoscan::Input<holoscan::schema::ImageT> frame;
  holoscan::Output<holoscan::schema::ImageT> policy;

 private:
  SyntheticPolicyConfig config_;
};

}  // namespace context_aware_encoding
