// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdio>
#include <memory>
#include <string>
#include <utility>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>

#include "run_progress.hpp"

namespace endoscopy_tool_tracking {

/// @brief Appends every encoded access unit to an elementary-stream file (.h264 / .hevc).
///
/// Terminal operator of --cae encode. VideoEncoderOp emits one access unit per frame (IPPP, no
/// lookahead while a delta-QP map is in use); each one counts toward run completion.
class EncodedStreamWriterOp final : public holoscan::Operator<> {
 public:
  EncodedStreamWriterOp(std::shared_ptr<RunProgress> progress, std::string path)
      : progress_(std::move(progress)), path_(std::move(path)) {}

  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(packets, "packets").queue_depth(8U);
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{packets});
    return result;
  }

  void start() override {
    // "x": fail rather than truncate a file that appeared after the command line was checked.
    file_ = std::fopen(path_.c_str(), "wbx");
    if (file_ == nullptr) {
      throw holoscan::RuntimeError(
          holoscan::ErrorCode::kInvalidArgument,
          "cannot create the encoded stream " + path_ + " (it must not exist yet)");
    }
  }

  void stop() override {
    if (file_ != nullptr) {
      const bool closed = std::fclose(file_) == 0;
      file_ = nullptr;
      if (!closed) {
        throw holoscan::RuntimeError(holoscan::ErrorCode::kFailure,
                                     "cannot finish writing the encoded stream " + path_);
      }
    }
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    auto sample = packets.receive();
    if (!sample) {
      return holoscan::make_unexpected(std::move(sample).error());
    }
    const holoscan::Tensor& packet = sample->data;
    const auto bytes = static_cast<std::size_t>(packet.nbytes());
    if (std::fwrite(packet.data(), 1U, bytes, file_) != bytes || std::fflush(file_) != 0) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kFailure,
                                                       "cannot write the encoded stream " + path_});
    }
    progress_->encoded.fetch_add(1U);
    progress_->finish_if_ready(context);
    return {};
  }

  /// One compressed access unit, host bytes.
  holoscan::Input<holoscan::Tensor> packets;

 private:
  std::shared_ptr<RunProgress> progress_;
  std::string path_;
  std::FILE* file_ = nullptr;
};

}  // namespace endoscopy_tool_tracking
