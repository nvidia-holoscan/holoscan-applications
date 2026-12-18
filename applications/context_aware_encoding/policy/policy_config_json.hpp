// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Strict JSON reading for policy configuration files, shared by every use case's config parser.
// Every error message starts with the name of the configuration being read, such as
// "CAE policy config" or "synthetic policy config".

#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "policy/policy_vocabulary.hpp"

namespace context_aware_encoding {

namespace cae_detail {

// Strict parser for the small JSON subset this configuration uses: objects, strings without
// escapes other than \" and \\, numbers, true, false and null. Arrays are rejected because the
// configuration has none.
struct JsonValue;
using JsonObject = std::vector<std::pair<std::string, JsonValue>>;
struct JsonValue {
  std::variant<std::nullptr_t, bool, double, std::string, JsonObject> value;
};

class JsonParser {
 public:
  // config_name prefixes every error message; it must outlive the parser.
  JsonParser(std::string_view text, std::string_view config_name)
      : text_(text), config_name_(config_name) {}

  JsonValue parse_document() {
    // JSON text is UTF-8 without a byte order mark (RFC 8259, section 8.1); name the problem
    // rather than report a syntax error at line 1.
    if (text_.starts_with("\xEF\xBB\xBF")) {
      throw std::invalid_argument(std::string(config_name_) +
                                  ": remove the UTF-8 byte order mark at the start of the file");
    }
    JsonValue value = parse_value(0U);
    skip_space();
    if (pos_ != text_.size()) fail("unexpected trailing content");
    return value;
  }

 private:
  [[noreturn]] void fail(const std::string& message) const {
    std::size_t line = 1U;
    for (std::size_t i = 0; i < pos_ && i < text_.size(); ++i) {
      if (text_[i] == '\n') ++line;
    }
    throw std::invalid_argument(std::string(config_name_) + ": " + message + " at line " +
                                std::to_string(line));
  }

  // JSON whitespace is exactly space, tab, line feed and carriage return.
  void skip_space() {
    while (pos_ < text_.size() && (text_[pos_] == ' ' || text_[pos_] == '\t' ||
                                   text_[pos_] == '\n' || text_[pos_] == '\r')) {
      ++pos_;
    }
  }

  void expect(char c) {
    skip_space();
    if (pos_ >= text_.size() || text_[pos_] != c) fail(std::string("expected '") + c + "'");
    ++pos_;
  }

  bool consume_literal(std::string_view literal) {
    if (text_.substr(pos_, literal.size()) != literal) return false;
    pos_ += literal.size();
    return true;
  }

  JsonValue parse_value(std::size_t depth) {
    if (depth > 8U) fail("nesting is too deep");
    skip_space();
    if (pos_ >= text_.size()) fail("unexpected end of input");
    const char c = text_[pos_];
    if (c == '{') return JsonValue{parse_object(depth)};
    if (c == '"') return JsonValue{parse_string()};
    if (c == '[') fail("arrays are not supported");
    if (consume_literal("true")) return JsonValue{true};
    if (consume_literal("false")) return JsonValue{false};
    if (consume_literal("null")) return JsonValue{nullptr};
    return JsonValue{parse_number()};
  }

  JsonObject parse_object(std::size_t depth) {
    expect('{');
    JsonObject object;
    skip_space();
    if (pos_ < text_.size() && text_[pos_] == '}') {
      ++pos_;
      return object;
    }
    while (true) {
      skip_space();
      std::string key = parse_string();
      for (const auto& [existing, unused] : object) {
        if (existing == key) fail("duplicate key \"" + key + "\"");
      }
      expect(':');
      object.emplace_back(std::move(key), parse_value(depth + 1U));
      skip_space();
      if (pos_ < text_.size() && text_[pos_] == ',') {
        ++pos_;
        continue;
      }
      expect('}');
      return object;
    }
  }

  std::string parse_string() {
    skip_space();
    if (pos_ >= text_.size() || text_[pos_] != '"') fail("expected a string");
    ++pos_;
    std::string result;
    while (pos_ < text_.size() && text_[pos_] != '"') {
      char c = text_[pos_++];
      if (static_cast<unsigned char>(c) < 0x20U) fail("control character in string");
      if (c == '\\') {
        if (pos_ >= text_.size()) break;
        c = text_[pos_++];
        if (c != '"' && c != '\\') fail("unsupported string escape");
      }
      result.push_back(c);
    }
    if (pos_ >= text_.size()) fail("unterminated string");
    ++pos_;
    return result;
  }

  // Count and skip decimal digits at the current position.
  std::size_t skip_digits() {
    const std::size_t first = pos_;
    while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    return pos_ - first;
  }

  // JSON number grammar: -?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?
  double parse_number() {
    const std::size_t start = pos_;
    if (pos_ < text_.size() && text_[pos_] == '-') ++pos_;
    const std::size_t integer_start = pos_;
    const std::size_t integer_digits = skip_digits();
    bool valid = integer_digits == 1U || (integer_digits > 1U && text_[integer_start] != '0');
    if (valid && pos_ < text_.size() && text_[pos_] == '.') {
      ++pos_;
      valid = skip_digits() > 0U;
    }
    if (valid && pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
      valid = skip_digits() > 0U;
    }
    double value{};
    const auto [end, error] = std::from_chars(text_.data() + start, text_.data() + pos_, value);
    if (!valid || (error != std::errc() && error != std::errc::result_out_of_range) ||
        end != text_.data() + pos_) {
      pos_ = start;
      fail("expected a value");
    }
    // A well-formed number whose magnitude a double cannot hold, such as 1e400. Underflow, such as
    // 1e-400, is library-dependent: libstdc++ (the supported toolchain) reports it as out of
    // range, so it is rejected here too; a library that returns 0 instead lets it parse as 0.
    if (error == std::errc::result_out_of_range || !std::isfinite(value)) {
      pos_ = start;
      fail("number out of range");
    }
    return value;
  }

  std::string_view text_;
  std::string_view config_name_;
  std::size_t pos_{};
};

[[nodiscard]] inline std::string lower(std::string_view text) {
  std::string result(text);
  for (char& c : result) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return result;
}

// Decimal digits only, without sign or leading zeros (as in the JSON number grammar).
[[nodiscard]] inline std::optional<std::uint32_t> exact_unsigned(std::string_view text) {
  if (text.size() > 1U && text.front() == '0') return std::nullopt;
  std::uint32_t value{};
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (text.empty() || error != std::errc() || end != text.data() + text.size()) {
    return std::nullopt;
  }
  return value;
}

[[nodiscard]] inline std::uint8_t parse_policy(const JsonValue& value, const std::string& where,
                                               std::string_view config_name) {
  if (const auto* name = std::get_if<std::string>(&value.value)) {
    const std::string key = lower(*name);
    for (std::size_t i = 0; i < kPolicyNames.size(); ++i) {
      if (kPolicyNames[i] == key) return static_cast<std::uint8_t>(i);
    }
    if (const auto number = exact_unsigned(key); number && *number <= kMaxPolicyValue) {
      return static_cast<std::uint8_t>(*number);
    }
  } else if (const auto* number = std::get_if<double>(&value.value)) {
    if (*number >= 0.0 && *number <= kMaxPolicyValue && std::floor(*number) == *number) {
      return static_cast<std::uint8_t>(*number);
    }
  }
  throw std::invalid_argument(std::string(config_name) + ": " + where +
                              " must be one of neutral, protect, protect_strong, deprioritize, "
                              "deprioritize_strong, or 0..4");
}

[[nodiscard]] inline float parse_threshold(const JsonValue& value, const std::string& where,
                                           std::string_view config_name) {
  const auto* number = std::get_if<double>(&value.value);
  if (number == nullptr || !(*number >= 0.0 && *number <= 1.0)) {
    throw std::invalid_argument(std::string(config_name) + ": " + where +
                                " must be a number in [0, 1]");
  }
  return static_cast<float>(*number);
}

// Read a whole configuration file. Every failure names the configuration, the path and the
// reason. Directories and other non-files are rejected explicitly; reading one would otherwise
// surface as a misleading JSON syntax error.
[[nodiscard]] inline std::string read_config_file(const std::string& path,
                                                  std::string_view config_name) {
  const std::string prefix = "cannot read " + std::string(config_name) + " " + path + ": ";
  std::error_code error;
  const bool regular = std::filesystem::is_regular_file(path, error);
  if (error) throw std::invalid_argument(prefix + error.message());
  if (!regular) throw std::invalid_argument(prefix + "not a readable regular file");
  errno = 0;
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::invalid_argument(
        prefix + (errno != 0 ? std::generic_category().message(errno) : "cannot open the file"));
  }
  std::ostringstream text;
  text << file.rdbuf();
  if (file.bad()) throw std::invalid_argument(prefix + "read error");
  return text.str();
}

}  // namespace cae_detail

}  // namespace context_aware_encoding
