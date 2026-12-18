// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Configuration of InferenceToPolicyOp: which policy each class of the endoscopy tool-tracking
// model (tool_loc_convlstm.onnx) maps to, read from JSON. use_cases/endoscopy/config.json holds
// the defaults, which equal those of CaePolicyConfig below.

#include <array>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

#include "policy/policy_config_json.hpp"
#include "policy/policy_vocabulary.hpp"

namespace context_aware_encoding {

// The model's policy-map geometry: one cell per mask cell, 107 columns by 60 rows.
inline constexpr std::size_t kToolClasses = 7U;
inline constexpr std::size_t kPolicyHeight = 60U;
inline constexpr std::size_t kPolicyWidth = 107U;
inline constexpr std::size_t kPolicyCells = kPolicyHeight * kPolicyWidth;

// Model class order of tool_loc_convlstm.onnx; class numbers in the JSON configuration index it.
inline constexpr std::array<std::string_view, kToolClasses> kToolClassNames{
    "grasper", "bipolar",   "hook",        "scissors",
    "clipper", "irrigator", "specimen_bag"};  // NOLINT(whitespace/indent_namespace)

// Starts every error message about this configuration.
inline constexpr std::string_view kCaePolicyConfigName = "CAE policy config";

struct CaePolicyConfig {
  float class_threshold{0.5F};
  float mask_threshold{0.5F};
  std::uint8_t background_policy{static_cast<std::uint8_t>(CaePolicy::kDeprioritize)};
  std::array<std::uint8_t, kToolClasses> class_policies{};  // all Neutral
};

namespace cae_detail {

// Resolve a class key: a class name (case-insensitive) or a class number 0..6.
[[nodiscard]] inline std::size_t parse_class(std::string_view key) {
  const std::string name = lower(key);
  for (std::size_t i = 0; i < kToolClassNames.size(); ++i) {
    if (kToolClassNames[i] == name) return i;
  }
  if (const auto number = exact_unsigned(name); number && *number < kToolClasses) {
    return *number;
  }
  std::string names;
  for (const auto& known : kToolClassNames) {
    names += (names.empty() ? "" : ", ") + std::string(known);
  }
  throw std::invalid_argument(std::string(kCaePolicyConfigName) + ": unknown class \"" +
                              std::string(key) + "\"; use a class number 0..6 or one of " + names);
}

}  // namespace cae_detail

// Parse a configuration document. Omitted fields keep the defaults of CaePolicyConfig.
[[nodiscard]] inline CaePolicyConfig parse_cae_policy_config(std::string_view text) {
  using cae_detail::JsonObject;
  using cae_detail::JsonParser;
  using cae_detail::JsonValue;
  using cae_detail::parse_class;
  using cae_detail::parse_policy;
  using cae_detail::parse_threshold;
  const std::string prefix = std::string(kCaePolicyConfigName) + ": ";
  const JsonValue document = JsonParser(text, kCaePolicyConfigName).parse_document();
  const auto* root = std::get_if<JsonObject>(&document.value);
  if (root == nullptr) throw std::invalid_argument(prefix + "expected a JSON object");

  CaePolicyConfig config;
  bool version_seen = false;
  for (const auto& [key, value] : *root) {
    if (key == "schema_version") {
      const auto* number = std::get_if<double>(&value.value);
      if (number == nullptr || *number != static_cast<double>(kPolicySchemaVersion)) {
        throw std::invalid_argument(prefix + "schema_version must be " +
                                    std::to_string(kPolicySchemaVersion));
      }
      version_seen = true;
    } else if (key == "class_threshold") {
      config.class_threshold = parse_threshold(value, key, kCaePolicyConfigName);
    } else if (key == "mask_threshold") {
      config.mask_threshold = parse_threshold(value, key, kCaePolicyConfigName);
    } else if (key == "background_policy") {
      config.background_policy = parse_policy(value, key, kCaePolicyConfigName);
    } else if (key == "classes") {
      const auto* classes = std::get_if<JsonObject>(&value.value);
      if (classes == nullptr) throw std::invalid_argument(prefix + "classes must be an object");
      std::array<bool, kToolClasses> seen{};
      for (const auto& [class_key, policy] : *classes) {
        const std::size_t index = parse_class(class_key);
        if (seen[index]) {
          throw std::invalid_argument(prefix + "class " + std::to_string(index) + " (" +
                                      std::string(kToolClassNames[index]) +
                                      ") is assigned more than once");
        }
        seen[index] = true;
        config.class_policies[index] =
            parse_policy(policy, "classes." + class_key, kCaePolicyConfigName);
      }
    } else {
      throw std::invalid_argument(prefix + "unknown field \"" + key + "\"");
    }
  }
  if (!version_seen) throw std::invalid_argument(prefix + "schema_version is required");
  return config;
}

// Read and parse a configuration file; see cae_detail::read_config_file for file errors.
[[nodiscard]] inline CaePolicyConfig load_cae_policy_config(const std::string& path) {
  return parse_cae_policy_config(cae_detail::read_config_file(path, kCaePolicyConfigName));
}

// One-line summary for startup logs and dump manifests.
[[nodiscard]] inline std::string describe(const CaePolicyConfig& config) {
  std::ostringstream text;
  text << "class_threshold=" << config.class_threshold
       << " mask_threshold=" << config.mask_threshold
       << " background=" << policy_name(config.background_policy) << " classes=";
  for (std::size_t i = 0; i < kToolClasses; ++i) {
    text << (i ? "," : "") << kToolClassNames[i] << ':' << policy_name(config.class_policies[i]);
  }
  return text.str();
}

// The configuration as one JSON object, for the policy dump's manifest. Thresholds carry enough
// digits to read back as the exact floats the kernel used. Every string written is a fixed
// policy or class name without characters that need JSON escaping.
[[nodiscard]] inline std::string config_json(const CaePolicyConfig& config) {
  std::ostringstream out;
  out << std::setprecision(std::numeric_limits<float>::max_digits10);
  out << "{\"class_threshold\": " << config.class_threshold
      << ", \"mask_threshold\": " << config.mask_threshold << ", \"background_policy\": \""
      << policy_name(config.background_policy) << "\", \"classes\": {";
  for (std::size_t i = 0; i < kToolClasses; ++i) {
    out << (i ? ", " : "") << '"' << kToolClassNames[i] << "\": \""
        << policy_name(config.class_policies[i]) << '"';
  }
  out << "}}";
  return out.str();
}

}  // namespace context_aware_encoding
