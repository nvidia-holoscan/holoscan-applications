// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <string>
#include <system_error>
#include <utility>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>

#include "common/run_progress.hpp"

namespace context_aware_encoding {

/// @brief Appends every encoded access unit to an elementary-stream file (.h264 / .hevc).
///
/// Terminal operator of --cae encode. VideoEncoderOp emits one access unit per frame (IPPP, no
/// lookahead while a delta-QP map is in use); each one counts toward run completion.
class EncodedStreamWriterOp final : public holoscan::Operator<> {
 public:
  EncodedStreamWriterOp(std::shared_ptr<RunProgress> progress, std::string path)
      : progress_(std::move(progress)), path_(std::move(path)) {}

  void setup(holoscan::OperatorSpec& spec) override {
    // The same depth as the lossless connection add_encoding_tail() makes from the encoder's
    // packets (encoding_tail.cpp); that connection sets the depth in use.
    spec.input(packets, "packets").queue_depth(2U);
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{packets});
    return result;
  }

  void start() override {
    // "x": fail rather than truncate a file that appeared after the command line was checked.
    errno = 0;
    file_ = std::fopen(path_.c_str(), "wbx");
    if (file_ == nullptr) {
      const int error = errno;
      std::string message =
          "cannot create the encoded stream " + path_ + ": " + reason(error, "unknown error");
      if (error == EEXIST) message += " (it must not exist yet)";
      throw holoscan::RuntimeError(
          error == EEXIST ? holoscan::ErrorCode::kInvalidArgument : holoscan::ErrorCode::kFailure,
          message);
    }
  }

  void stop() override {
    if (file_ != nullptr) {
      errno = 0;
      const bool closed = std::fclose(file_) == 0;
      file_ = nullptr;
      if (!closed) {
        const int error = errno;
        throw holoscan::RuntimeError(holoscan::ErrorCode::kFailure,
                                     "cannot finish writing the encoded stream " + path_ + ": " +
                                         reason(error, "unknown error"));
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
    errno = 0;
    bool written = std::fwrite(packet.data(), 1U, bytes, file_) == bytes;
    // A write that stored fewer bytes without setting errno is reported as a short write.
    const char* fallback = "short write";
    if (written) {
      errno = 0;
      written = std::fflush(file_) == 0;
      fallback = "unknown error";
    }
    if (!written) {
      const int error = errno;
      return holoscan::make_unexpected(holoscan::Error{
          holoscan::ErrorCode::kFailure,
          "cannot write the encoded stream " + path_ + ": " + reason(error, fallback)});
    }
    progress_->encoded.fetch_add(1U);
    progress_->finish_if_ready(context);
    return {};
  }

  /// One compressed access unit, host bytes.
  holoscan::Input<holoscan::Tensor> packets;

 private:
  // The reason in errno, captured right after the failing call; fallback when it set none.
  [[nodiscard]] static std::string reason(int error, const char* fallback) {
    return error != 0 ? std::generic_category().message(error) : std::string(fallback);
  }

  std::shared_ptr<RunProgress> progress_;
  std::string path_;
  std::FILE* file_ = nullptr;
};

}  // namespace context_aware_encoding
