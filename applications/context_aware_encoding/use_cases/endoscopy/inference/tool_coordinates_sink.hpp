// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <utility>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/core/tensor_contract.hpp>

namespace context_aware_encoding {

// Consumes the model's tool coordinates, FP32 [1,7,2] in device memory. The policy maps use only
// the probabilities and masks, but LstmInferenceOp publishes every model output and a
// publication needs a consumer, so this operator takes each sample and releases it.
class ToolCoordinatesSinkOp final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    const holoscan::TensorRepresentation device_float{
        .memory_kind = holoscan::MemoryKind::kCudaDevice,
        .dtype = kCoordinateDtype,
        .rank = 3U,
        .strides = holoscan::TensorStridePolicy::kContiguousOnly,
    };
    spec.input(scaled_coords, "scaled_coords")
        .queue_depth(2U)
        .expects_tensor(holoscan::TensorInputSpec{.representation = device_float});
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{scaled_coords});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& /*context*/) override {
    auto sample = scaled_coords.receive();
    if (!sample) return holoscan::make_unexpected(std::move(sample).error());
    return {};
  }

  holoscan::Input<holoscan::Tensor> scaled_coords;

 private:
  static constexpr DLDataType kCoordinateDtype{kDLFloat, 32U, 1U};  // FP32
};

}  // namespace context_aware_encoding
