// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Configuration of the synthetic use case and its policy pattern, read from JSON.
// use_cases/synthetic/config.json holds the defaults, which equal SyntheticPolicyConfig below.
// Needs neither the SDK nor CUDA, so the configuration test runs in hosted CI.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

#include "policy/policy_config_json.hpp"
#include "policy/policy_vocabulary.hpp"

namespace context_aware_encoding {

inline constexpr std::uint32_t kMaxSyntheticGridSide = 1024U;

// Starts every error message about this configuration.
inline constexpr std::string_view kSyntheticPolicyConfigName = "synthetic policy config";

// Defaults equal use_cases/synthetic/config.json: the HEVC block grid of an 854x480 frame.
struct SyntheticPolicyConfig {
  std::uint32_t grid_width{27U};
  std::uint32_t grid_height{15U};
  std::uint32_t band_width{3U};
};

// Policy of cell (row, column) in the frame with 1-based number frame_id. Shared by the kernel
// and the tests.
[[nodiscard]] CAE_HOST_DEVICE constexpr std::uint8_t synthetic_policy(std::uint32_t row,
                                                                      std::uint32_t column,
                                                                      std::uint32_t band_width,
                                                                      std::uint64_t frame_id) {
  const std::uint64_t band = (row + column) / band_width + frame_id;
  return static_cast<std::uint8_t>(band % (kMaxPolicyValue + 1U));
}

namespace cae_detail {

[[nodiscard]] inline std::uint32_t parse_grid_value(const JsonValue& value, const std::string& key,
                                                    std::uint32_t maximum) {
  const auto* number = std::get_if<double>(&value.value);
  if (number == nullptr || !(*number >= 1.0 && *number <= maximum) ||
      static_cast<double>(static_cast<std::uint32_t>(*number)) != *number) {
    throw std::invalid_argument(std::string(kSyntheticPolicyConfigName) + ": " + key +
                                " must be an integer 1.." + std::to_string(maximum));
  }
  return static_cast<std::uint32_t>(*number);
}

}  // namespace cae_detail

// Parse a configuration document. Omitted fields keep the defaults of SyntheticPolicyConfig.
[[nodiscard]] inline SyntheticPolicyConfig parse_synthetic_policy_config(std::string_view text) {
  using cae_detail::JsonObject;
  using cae_detail::JsonValue;
  const std::string prefix = std::string(kSyntheticPolicyConfigName) + ": ";
  const JsonValue document =
      cae_detail::JsonParser(text, kSyntheticPolicyConfigName).parse_document();
  const auto* root = std::get_if<JsonObject>(&document.value);
  if (root == nullptr) throw std::invalid_argument(prefix + "expected a JSON object");
  SyntheticPolicyConfig config;
  bool version_seen = false;
  for (const auto& [key, value] : *root) {
    if (key == "schema_version") {
      const auto* number = std::get_if<double>(&value.value);
      if (number == nullptr || *number != static_cast<double>(kPolicySchemaVersion)) {
        throw std::invalid_argument(prefix + "schema_version must be " +
                                    std::to_string(kPolicySchemaVersion));
      }
      version_seen = true;
    } else if (key == "grid_width") {
      config.grid_width = cae_detail::parse_grid_value(value, key, kMaxSyntheticGridSide);
    } else if (key == "grid_height") {
      config.grid_height = cae_detail::parse_grid_value(value, key, kMaxSyntheticGridSide);
    } else if (key == "band_width") {
      config.band_width = cae_detail::parse_grid_value(value, key, kMaxSyntheticGridSide);
    } else {
      throw std::invalid_argument(prefix + "unknown field \"" + key + "\"");
    }
  }
  if (!version_seen) throw std::invalid_argument(prefix + "schema_version is required");
  return config;
}

// Read and parse a configuration file; see cae_detail::read_config_file for file errors.
[[nodiscard]] inline SyntheticPolicyConfig load_synthetic_policy_config(const std::string& path) {
  return parse_synthetic_policy_config(
      cae_detail::read_config_file(path, kSyntheticPolicyConfigName));
}

}  // namespace context_aware_encoding
