// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstdint>

#include <holoscan/core/execution_context.hpp>

namespace context_aware_encoding {

// Shared by the terminal consumers, and read by main.cpp to detect a stalled run. Completion is
// requested only after every active lossless branch has handled every frame; stopping at source
// EOF would discard queued work.
struct RunProgress {
  std::uint32_t expected{};
  bool encode{};                          // --cae encode: the encoded stream must also be complete
  std::atomic<std::uint32_t> policies{};  // policy maps checked by the policy sink
  std::atomic<std::uint32_t> encoded{};   // access units written by --cae encode

  // Policy maps plus access units completed so far; it grows whenever the run makes progress.
  [[nodiscard]] std::uint64_t completed() const noexcept {
    return std::uint64_t{policies.load()} + encoded.load();
  }

  void finish_if_ready(holoscan::ExecutionContext& context) const {
    if (policies.load() == expected && (!encode || encoded.load() == expected)) {
      context.request_completion();
    }
  }
};

}  // namespace context_aware_encoding
