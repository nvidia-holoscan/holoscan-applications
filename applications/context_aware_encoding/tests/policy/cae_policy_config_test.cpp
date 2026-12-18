// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of the use cases' policy JSON configurations. argv[1] and argv[2] are the
// shipped use_cases/endoscopy/config.json and use_cases/synthetic/config.json. Every rejection is
// checked for its message, which starts with the name of the configuration being read.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include "policy/inference_to_policy/inference_to_policy_config.hpp"
#include "use_cases/synthetic/synthetic_policy_config.hpp"

namespace endo = context_aware_encoding;

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

// action must throw std::invalid_argument whose message starts with prefix and contains
// expected_text; what names the input in failures.
void require_invalid(const std::function<void()>& action, std::string_view prefix,
                     std::string_view expected_text, const std::string& what) {
  try {
    action();
  } catch (const std::invalid_argument& error) {
    const std::string_view message(error.what());
    require(message.starts_with(prefix) && message.find(expected_text) != std::string_view::npos,
            "unexpected error for " + what + ": " + std::string(message) + " (expected \"" +
                std::string(prefix) + "...\" containing \"" + std::string(expected_text) + "\")");
    return;
  }
  throw std::runtime_error("accepted invalid input: " + what);
}

void require_rejected(std::string_view json, std::string_view expected_text) {
  require_invalid([json] { (void)endo::parse_cae_policy_config(json); },
                  "CAE policy config: ", expected_text, std::string(json));
}

void require_synthetic_rejected(std::string_view json, std::string_view expected_text) {
  require_invalid([json] { (void)endo::parse_synthetic_policy_config(json); },
                  "synthetic policy config: ", expected_text, std::string(json));
}

bool same(const endo::CaePolicyConfig& a, const endo::CaePolicyConfig& b) {
  return a.class_threshold == b.class_threshold && a.mask_threshold == b.mask_threshold &&
         a.background_policy == b.background_policy && a.class_policies == b.class_policies;
}

}  // namespace

int main(int argc, char** argv) try {
  require(argc == 3, "usage: cae_policy_config_test endoscopy/config.json synthetic/config.json");

  // The shipped default files and the built-in defaults must agree.
  const auto shipped = endo::load_cae_policy_config(argv[1]);
  require(same(shipped, endo::CaePolicyConfig{}),
          "use_cases/endoscopy/config.json differs from the built-in defaults");
  require(shipped.background_policy == 3U, "default background must be deprioritize");

  // Names (case-insensitive), numbers and numeric strings select classes and policies.
  const auto mapped = endo::parse_cae_policy_config(R"({
    "schema_version": 1, "class_threshold": 0.25, "mask_threshold": 0.75,
    "background_policy": 4,
    "classes": {"Grasper": "protect", "1": "PROTECT_STRONG", "hook": 3, "6": "1"}})");
  require(mapped.class_threshold == 0.25F && mapped.mask_threshold == 0.75F, "thresholds");
  require(mapped.background_policy == 4U, "numeric background policy");
  require(mapped.class_policies[0] == 1U && mapped.class_policies[1] == 2U &&
              mapped.class_policies[2] == 3U && mapped.class_policies[6] == 1U,
          "class mapping by name and number");
  require(mapped.class_policies[3] == 0U && mapped.class_policies[4] == 0U &&
              mapped.class_policies[5] == 0U,
          "unlisted classes (scissors, clipper, irrigator) must be neutral");

  // Only schema_version is required.
  const auto minimal = endo::parse_cae_policy_config(R"({"schema_version": 1})");
  require(same(minimal, endo::CaePolicyConfig{}), "omitted fields must keep defaults");

  require_rejected(R"({"classes": {}})", "schema_version is required");
  require_rejected(R"({"schema_version": 2})", "schema_version must be 1");
  require_rejected(R"({"schema_version": 1, "extra": 1})", "unknown field");
  require_rejected(R"({"schema_version": 1, "classes": {"forceps": "protect"}})", "unknown class");
  require_rejected(R"({"schema_version": 1, "classes": {"7": "protect"}})", "unknown class");
  require_rejected(R"({"schema_version": 1, "classes": {"01": "protect"}})", "unknown class");
  require_rejected(R"({"schema_version": 1, "classes": {"hook": "01"}})", "must be one of");
  require_rejected(R"({"schema_version": 1, "classes": {"0": "protect", "grasper": "neutral"}})",
                   "more than once");
  require_rejected(R"({"schema_version": 1, "classes": {"hook": "protect", "hook": "neutral"}})",
                   "duplicate key");
  require_rejected(R"({"schema_version": 1, "classes": {"hook": "boost"}})", "must be one of");
  require_rejected(R"({"schema_version": 1, "classes": {"hook": 5}})", "must be one of");
  require_rejected(R"({"schema_version": 1, "classes": {"hook": 1.5}})", "must be one of");
  require_rejected(R"({"schema_version": 1, "background_policy": "loud"})", "must be one of");
  require_rejected(R"({"schema_version": 1, "class_threshold": 1.5})", "in [0, 1]");
  require_rejected(R"({"schema_version": 1, "mask_threshold": "0.5"})", "in [0, 1]");
  require_rejected(R"({"schema_version": 1, "classes": ["hook"]})", "arrays are not supported");
  require_rejected(R"({"schema_version": 1,})", "expected a string");
  require_rejected(R"({"schema_version": 1} trailing)", "trailing content");
  require_rejected(R"([1])", "arrays are not supported");
  require_rejected("\xEF\xBB\xBF{\"schema_version\": 1}", "byte order mark");
  require_rejected("1", "expected a JSON object");
  require_rejected(R"({"schema_version": 1, "classes": "hook"})", "classes must be an object");

  // Strings: control characters, escapes other than \" and \\, and missing closing quotes.
  require_rejected("{\"schema_version\": 1, \"classes\": {\"ho\x01ok\": 1}}", "control character");
  require_rejected(R"({"schema_version": 1, "classes": {"ho\nok": 1}})",
                   "unsupported string escape");
  require_rejected(R"({"schema_version": 1, "classes": {"hook)", "unterminated string");

  // Numbers follow the JSON grammar; whitespace is only space, tab, LF and CR.
  const auto exponent = endo::parse_cae_policy_config(
      R"({"schema_version": 1.0, "class_threshold": 5e-1, "mask_threshold": 2.5E-1})");
  require(exponent.class_threshold == 0.5F && exponent.mask_threshold == 0.25F, "exponents");
  require_rejected(R"({"schema_version": 01})", "expected a value");
  require_rejected(R"({"schema_version": 1, "class_threshold": .5})", "expected a value");
  require_rejected(R"({"schema_version": 1, "class_threshold": 1.})", "expected a value");
  require_rejected(R"({"schema_version": 1, "class_threshold": +0.5})", "expected a value");
  require_rejected(R"({"schema_version": 1, "class_threshold": 1e})", "expected a value");
  require_rejected("{\"schema_version\":\v1}", "expected a value");
  // Well-formed numbers a double cannot hold.
  require_rejected(R"({"schema_version": 1, "class_threshold": 1e999})", "number out of range");
  require_rejected(R"({"schema_version": 1, "class_threshold": -1e999})", "number out of range");
  // Underflow: libstdc++'s from_chars reports it as out of range (other libraries may not).
  require_rejected(R"({"schema_version": 1, "class_threshold": 1e-400})", "number out of range");

  // Nesting: depth 8 parses (then fails as an unknown field), depth 9 is rejected.
  require_rejected(
      R"({"schema_version": 1, "x": {"a": {"b": {"c": {"d": {"e": {"f": {"g": {}}}}}}}}})",
      "unknown field");
  require_rejected(
      R"({"schema_version": 1, "x": {"a": {"b": {"c": {"d": {"e": {"f": {"g": {"h": {}}}}}}}}}})",
      "nesting is too deep");

  // The shared file loader: a directory and a missing file are rejected, naming the
  // configuration, the path and the reason.
  const std::string directory = std::filesystem::path(argv[1]).parent_path().string();
  const std::string missing =
      (std::filesystem::path(argv[1]).parent_path() / "no-such-config.json").string();
  require_invalid([&] { (void)endo::load_cae_policy_config(directory); },
                  "cannot read CAE policy config " + directory + ": ",
                  "not a readable regular file", "the directory " + directory);
  const std::string not_found =
      std::make_error_code(std::errc::no_such_file_or_directory).message();
  require_invalid([&] { (void)endo::load_cae_policy_config(missing); },
                  "cannot read CAE policy config " + missing + ": ", not_found,
                  "the missing file " + missing);
  require_invalid([&] { (void)endo::load_synthetic_policy_config(missing); },
                  "cannot read synthetic policy config " + missing + ": ", not_found,
                  "the missing file " + missing);

  // One priority order shared by host code and the kernel; values outside 0..4 rank lowest.
  require(endo::policy_rank(2U) > endo::policy_rank(1U) &&
              endo::policy_rank(1U) > endo::policy_rank(0U) &&
              endo::policy_rank(0U) > endo::policy_rank(3U) &&
              endo::policy_rank(3U) > endo::policy_rank(4U),
          "policy priority order");
  require(endo::policy_rank(endo::kInvalidPolicyValue) < endo::policy_rank(4U),
          "non-policy values must rank below every policy");

  // The synthetic use case: shipped defaults, parsing and rejection.
  const auto synthetic = endo::load_synthetic_policy_config(argv[2]);
  const endo::SyntheticPolicyConfig synthetic_defaults;
  require(synthetic.grid_width == synthetic_defaults.grid_width &&
              synthetic.grid_height == synthetic_defaults.grid_height &&
              synthetic.band_width == synthetic_defaults.band_width,
          "use_cases/synthetic/config.json differs from the built-in defaults");
  const auto grid = endo::parse_synthetic_policy_config(
      R"({"schema_version": 1, "grid_width": 107, "grid_height": 60, "band_width": 1})");
  require(grid.grid_width == 107U && grid.grid_height == 60U && grid.band_width == 1U,
          "synthetic grid fields");
  require_synthetic_rejected(R"({"grid_width": 4})", "schema_version is required");
  require_synthetic_rejected(R"({"schema_version": 2})", "schema_version must be 1");
  require_synthetic_rejected(R"({"schema_version": 1, "grid_width": 0})",
                             "grid_width must be an integer 1..1024");
  require_synthetic_rejected(R"({"schema_version": 1, "grid_height": 1025})",
                             "grid_height must be an integer 1..1024");
  require_synthetic_rejected(R"({"schema_version": 1, "band_width": 2.5})",
                             "band_width must be an integer 1..1024");
  require_synthetic_rejected(R"({"schema_version": 1, "pattern": 1})", "unknown field \"pattern\"");
  require_synthetic_rejected("[1]", "arrays are not supported");
  require_synthetic_rejected("1", "expected a JSON object");
  require_synthetic_rejected("\xEF\xBB\xBF{\"schema_version\": 1}",
                             "remove the UTF-8 byte order mark");
  require_synthetic_rejected(R"({"schema_version": 1, "grid_width": 1e999})",
                             "number out of range at line 1");
  // Every policy appears within five consecutive bands, and the pattern moves one band per frame.
  for (std::uint8_t band = 0; band <= endo::kMaxPolicyValue; ++band) {
    require(endo::synthetic_policy(0U, band * 3U, 3U, 5U) == (band + 5U) % 5U,
            "synthetic band pattern");
  }
  require(endo::synthetic_policy(2U, 4U, 3U, 7U) == endo::synthetic_policy(2U, 4U, 3U, 2U),
          "synthetic pattern repeats every five frames");

  std::cout << "CAE policy configuration tests passed\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "FAIL: " << error.what() << '\n';
  return 1;
}
