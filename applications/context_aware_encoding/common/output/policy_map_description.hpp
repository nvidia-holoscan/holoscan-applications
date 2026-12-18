// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>

namespace context_aware_encoding {

// What a use case states about the policy maps it produces, for the policy sink's checks and dump.
struct PolicyMapDescription {
  std::uint32_t width{};    // cells per row; every map must have exactly this geometry
  std::uint32_t height{};   // rows
  std::string cells;        // what a cell is, for the dump's README, e.g. "the model's mask cells"
  std::string config_json;  // the use case's policy configuration, as one complete JSON object;
                            // the dump's manifest.json embeds it verbatim
};

}  // namespace context_aware_encoding
