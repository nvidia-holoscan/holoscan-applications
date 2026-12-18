// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/logger/logger.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/time/time_point.hpp>

#include "common/output/policy_map_description.hpp"
#include "common/output/policy_view.hpp"
#include "common/run_progress.hpp"
#include "policy/policy_vocabulary.hpp"

namespace context_aware_encoding {

// Terminal consumer of policy maps, in both --cae modes.
//
// For every map it checks the contract of use_cases/use_case.hpp, in this order: frame identity,
// width, height, encoding, data tensor, dtype, memory kind, rank, shape, packed row-major layout,
// size and header. It then copies the policy bytes to the host, rejects values outside 0..4
// (including the 255 invalid-input marker), counts the frame toward run completion and optionally
// writes a diagnostic dump. The host copy happens here, at the end of the graph, and never in the
// policy producer. Every error it returns starts with "CaePolicySinkOp: ".
//
// Dump layout (only when a dump directory is configured):
//   README.md                 guide for people: layout, color legend, how to read the raw values
//   manifest.json             run-level description: geometry, legend, palette, configuration used
//   frames.jsonl              one JSON line per frame: frame_id, capture time, files, counts
//   policy/policy_NNNNNN.pgm  plain-text PGM (P2) holding the policy values of one frame
//   view/view_NNNNNN.png      the same map scaled to the source size, colored by policy
class CaePolicySinkOp final : public holoscan::Operator<> {
 public:
  // dump_directory: a directory to create when the run starts, or empty for no dump. A trailing
  // separator is ignored.
  CaePolicySinkOp(std::shared_ptr<RunProgress> progress, std::string use_case,
                  PolicyMapDescription map, const std::string& dump_directory,
                  std::uint32_t source_width, std::uint32_t source_height)
      : progress_(std::move(progress)),
        use_case_(std::move(use_case)),
        map_(std::move(map)),
        cells_(static_cast<std::size_t>(map_.width) * map_.height),
        dump_directory_(without_trailing_separator(dump_directory)),
        source_width_(source_width),
        source_height_(source_height) {}

  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(policy, "policy").queue_depth(2U);
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{policy});
    return result;
  }

  void start() override {
    next_frame_ = 1U;
    if (dump_directory_.empty()) return;
    std::error_code error;
    if (dump_directory_.has_parent_path()) {
      std::filesystem::create_directories(dump_directory_.parent_path(), error);
      if (error) {
        throw holoscan::RuntimeError{
            holoscan::ErrorCode::kFailure,
            "cannot create " + dump_directory_.parent_path().string() + ": " + error.message()};
      }
    }
    // Create the final directory exclusively, so a concurrent run that passed the same startup
    // check cannot share it and overwrite these files.
    if (!std::filesystem::create_directory(dump_directory_, error)) {
      throw holoscan::RuntimeError{
          holoscan::ErrorCode::kFailure,
          error ? "cannot create policy dump directory " + dump_directory_.string() + ": " +
                      error.message()
                : "policy dump directory already exists: " + dump_directory_.string()};
    }
    for (const char* subdirectory : {kPolicySubdirectory, kViewSubdirectory}) {
      if (!std::filesystem::create_directory(dump_directory_ / subdirectory, error)) {
        throw holoscan::RuntimeError{holoscan::ErrorCode::kFailure,
                                     "cannot create " + (dump_directory_ / subdirectory).string() +
                                         ": " + (error ? error.message() : "it already exists")};
      }
    }
    write_manifest();
    write_readme();
    frames_.open(dump_directory_ / "frames.jsonl", std::ios::trunc);
    if (!frames_) {
      throw holoscan::RuntimeError{holoscan::ErrorCode::kFailure,
                                   "cannot create " + (dump_directory_ / "frames.jsonl").string()};
    }
  }

  void stop() override {
    if (frames_.is_open()) {
      frames_.close();
      if (frames_.fail()) {
        throw holoscan::RuntimeError{
            holoscan::ErrorCode::kFailure,
            "failed to close " + (dump_directory_ / "frames.jsonl").string()};
      }
    }
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    auto fail =
        [](const std::string& message,
           holoscan::ErrorCode code =
               holoscan::ErrorCode::kInvalidArgument) -> holoscan::expected<void, holoscan::Error> {
      holoscan::Error error{code, std::string(kErrorPrefix) + message};
      HOLOSCAN_LOG_ERROR("{}", error.message);
      return holoscan::make_unexpected(std::move(error));
    };
    auto view = policy.selected_sample();
    if (!view) {
      // The SDK's error, kept whole but for the message, which gains the operator's name and
      // keeps the SDK's text (or the code's name when that text is empty).
      holoscan::Error error = std::move(view).error();
      const std::string reason = error.message.empty()
                                     ? std::string(holoscan::error_code_name(error.code))
                                     : error.message;
      error.message = std::string(kErrorPrefix) + "no policy map: " + reason;
      HOLOSCAN_LOG_ERROR("{}", error.message);
      return holoscan::make_unexpected(std::move(error));
    }
    const auto& sample = view->sample();
    const holoscan::schema::ImageT& image = sample.data;
    const std::uint64_t frame = sample.metadata.frame_id;
    if (frame != next_frame_) {
      return fail("policy frame_id " + std::to_string(frame) + " does not match expected frame " +
                  std::to_string(next_frame_));
    }
    if (const std::string problem = contract_violation(image); !problem.empty()) {
      return fail("malformed policy map at frame " + std::to_string(frame) + ": " + problem);
    }

    std::vector<std::uint8_t> host(cells_);
    auto copied = image.data->copy_to_host(host.data(), host.size(), context.cuda_stream().get());
    if (!copied) {
      // The map met its contract, so a failed copy is a runtime failure, not a bad argument.
      return fail("failed to read policy map at frame " + std::to_string(frame) + ": " +
                      copied.error().message,
                  holoscan::ErrorCode::kFailure);
    }
    std::array<std::size_t, kMaxPolicyValue + 1U> counts{};
    for (const std::uint8_t value : host) {
      if (value > kMaxPolicyValue) {
        return fail("invalid inference output at frame " + std::to_string(frame) +
                    " (policy value " + std::to_string(value) + ")");
      }
      ++counts[value];
    }
    if (!dump_directory_.empty()) {
      // The capture time the sample carries (SDK canonical), not the header's copy of it.
      if (auto dumped = dump(frame, sample.metadata.capture_time(), host, counts); !dumped) {
        return dumped;
      }
    }
    ++next_frame_;
    progress_->policies.fetch_add(1U);
    progress_->finish_if_ready(context);
    return {};
  }

  holoscan::Input<holoscan::schema::ImageT> policy;

 private:
  static std::filesystem::path without_trailing_separator(const std::string& directory) {
    std::filesystem::path path(directory);
    if (!path.empty() && !path.has_filename()) path = path.parent_path();
    return path;
  }

  // The first part of the policy-map contract (use_cases/use_case.hpp) that image breaks, or an
  // empty string. The values themselves are checked after the host copy.
  [[nodiscard]] std::string contract_violation(const holoscan::schema::ImageT& image) const {
    if (image.width != static_cast<std::int64_t>(map_.width)) {
      return "width " + std::to_string(image.width) + ", expected " + std::to_string(map_.width);
    }
    if (image.height != static_cast<std::int64_t>(map_.height)) {
      return "height " + std::to_string(image.height) + ", expected " + std::to_string(map_.height);
    }
    if (image.encoding != holoscan::schema::ImageEncoding_MONO8) {
      return "encoding " + std::to_string(static_cast<int>(image.encoding)) + ", expected MONO8";
    }
    if (!image.data) return "no data tensor";
    const DLDataType dtype = image.data->dtype();
    if (dtype.code != kDLUInt || dtype.bits != 8U || dtype.lanes != 1U) {
      return "dtype is not uint8";
    }
    if (image.data->device().device_type != kDLCUDA) return "data is not in CUDA device memory";
    if (image.data->ndim() != 2) {
      return "data rank " + std::to_string(image.data->ndim()) + ", expected 2";
    }
    const std::span<const std::int64_t> shape = image.data->shape_span();
    if (shape.size() != 2U) return "data has no shape";
    if (shape[0] != static_cast<std::int64_t>(map_.height) ||
        shape[1] != static_cast<std::int64_t>(map_.width)) {
      return "data shape [" + std::to_string(shape[0]) + ", " + std::to_string(shape[1]) +
             "], expected [" + std::to_string(map_.height) + ", " + std::to_string(map_.width) +
             "]";
    }
    if (!image.data->is_contiguous()) return "data is not packed row-major";
    const std::int64_t bytes = image.data->nbytes();
    if (bytes < 0 || static_cast<std::uint64_t>(bytes) != cells_) {
      return "size " + std::to_string(bytes) + " bytes, expected " + std::to_string(cells_);
    }
    if (!image.header) return "no header";
    return {};
  }

  // text as the contents of a JSON string, without the quotes.
  static std::string json_escape(std::string_view text) {
    std::string result;
    result.reserve(text.size());
    for (const char c : text) {
      switch (c) {
        case '"':
          result += "\\\"";
          break;
        case '\\':
          result += "\\\\";
          break;
        case '\n':
          result += "\\n";
          break;
        case '\r':
          result += "\\r";
          break;
        case '\t':
          result += "\\t";
          break;
        default:
          if (static_cast<unsigned char>(c) < 0x20U) {
            std::array<char, 8> escaped{};
            std::snprintf(escaped.data(), escaped.size(), "\\u%04x",
                          static_cast<unsigned int>(static_cast<unsigned char>(c)));
            result += escaped.data();
          } else {
            result += c;  // UTF-8 bytes pass through unchanged, as JSON allows
          }
      }
    }
    return result;
  }

  void write_manifest() const {
    const auto path = dump_directory_ / "manifest.json";
    std::ofstream out(path, std::ios::trunc);
    // Every string is escaped except config_json, which the use case supplies as a complete JSON
    // object (PolicyMapDescription) and is embedded as is.
    out << "{\n  \"policy_schema_version\": " << kPolicySchemaVersion << ",\n"
        << "  \"use_case\": \"" << json_escape(use_case_) << "\",\n"
        << "  \"map\": {\"width\": " << map_.width << ", \"height\": " << map_.height
        << ", \"dtype\": \"uint8\", \"layout\": \"row-major\", \"file_format\": \"plain-pgm\", "
        << "\"maxval\": " << int{kMaxPolicyValue} << "},\n"
        << "  \"source\": {\"width\": " << source_width_ << ", \"height\": " << source_height_
        << "},\n"
        << "  \"files\": {\"policy\": \"" << kPolicySubdirectory
        << "/policy_NNNNNN.pgm\", \"view\": \"" << kViewSubdirectory << "/view_NNNNNN.png\"},\n"
        << "  \"view\": {\"width\": " << source_width_ << ", \"height\": " << source_height_
        << ", \"file_format\": \"png\", \"color_type\": \"indexed\", \"pixel\": \"policy value of "
           "the covering cell, as in cell_to_source_pixels\", \"palette\": {";
    for (std::size_t i = 0; i <= kMaxPolicyValue; ++i) {
      const Rgb8& color = kPolicyViewPalette[i];
      out << (i ? ", " : "") << '"' << kPolicyNames[i] << "\": [" << int{color.r} << ", "
          << int{color.g} << ", " << int{color.b} << ']';
    }
    const std::string cell_rule =
        "the map spans the whole frame: source pixel x lies in column floor((2x+1)*" +
        std::to_string(map_.width) + "/(2W)) and pixel y in row floor((2y+1)*" +
        std::to_string(map_.height) + "/(2H)) (pixel centres); cells are " + map_.cells;
    out << "}},\n"
        << "  \"cell_to_source_pixels\": \"" << json_escape(cell_rule) << "\",\n"
        << "  \"frame_id\": \"1-based processed frame number; equals the source frame number "
           "unless the video loops\",\n"
        << "  \"policy_legend\": {";
    for (std::size_t i = 0; i <= kMaxPolicyValue; ++i) {
      out << (i ? ", " : "") << '"' << i << "\": \"" << kPolicyNames[i] << '"';
    }
    out << "},\n  \"invalid_value\": " << static_cast<int>(kInvalidPolicyValue) << ",\n"
        << "  \"config\": " << map_.config_json << "\n}\n";
    out.close();  // flush now so a write error is reported below
    if (!out) {
      throw holoscan::RuntimeError{holoscan::ErrorCode::kFailure, "cannot write " + path.string()};
    }
  }

  // A guide for people opening the dump: layout, legend, and how to read the raw values.
  void write_readme() const {
    static constexpr std::array<std::string_view, kMaxPolicyValue + 1U> kMeanings{
        "No change", "Keep more quality", "Keep much more quality", "Spend fewer bits",
        "Spend many fewer bits"};
    const std::string cells = std::to_string(cells_);
    const std::string width = std::to_string(map_.width);
    const auto path = dump_directory_ / "README.md";
    std::ofstream out(path, std::ios::trunc);
    out << "# CAE policy dump\n\n"
        << "Written by `context_aware_encoding --use-case " << use_case_
        << " --cae-policy-dump`. It holds one "
           "policy map per processed frame: which encoding policy applies to each cell of the "
           "frame.\n\n"
        << "## Layout\n\n"
        << "| Path | Contents |\n| --- | --- |\n"
        << "| `README.md` | This guide |\n"
        << "| `manifest.json` | Run description for scripts: map geometry, source size, "
           "cell-to-pixel rule, policy legend, view palette and the policy configuration used |\n"
        << "| `frames.jsonl` | One JSON object per line, one line per frame (see below) |\n"
        << "| `" << kPolicySubdirectory << "/policy_NNNNNN.pgm` | The policy map of frame NNNNNN, "
        << "as numbers you can read in a text editor |\n"
        << "| `" << kViewSubdirectory << "/view_NNNNNN.png` | The same map as a colored image |\n\n"
        << "`NNNNNN` is the frame_id with at least six digits: `" << kPolicySubdirectory
        << "/policy_000001.pgm` is frame 1. Sort by frame_id, not by file name, if a run has more "
           "than 999999 frames.\n\n"
        << "## Policy values\n\n"
        << "| Value | Policy | Meaning | View color | RGB |\n| --- | --- | --- | --- | --- |\n";
    for (std::size_t i = 0; i <= kMaxPolicyValue; ++i) {
      const Rgb8& color = kPolicyViewPalette[i];
      out << "| " << i << " | `" << kPolicyNames[i] << "` | " << kMeanings[i] << " | "
          << kPolicyViewColorNames[i] << " | " << int{color.r} << ", " << int{color.g} << ", "
          << int{color.b} << " |\n";
    }
    out << "\nEvery value in this dump is in 0-" << int{kMaxPolicyValue}
        << ": the application checks each map and stops before dumping one with any other "
           "value.\n\n"
        << "## Map geometry\n\n"
        << "A map has " << map_.height << " rows of " << map_.width << " cells (" << cells
        << " cells) and covers the whole " << source_width_ << "x" << source_height_
        << " source frame. Source pixel (x, y) belongs to the cell that contains the pixel's "
           "centre: column `floor((2x+1)*"
        << map_.width << "/(2*" << source_width_ << "))` and row `floor((2y+1)*" << map_.height
        << "/(2*" << source_height_ << "))`. The views use the same rule. The cells are "
        << map_.cells << ".\n\n"
        << "## Raw maps: `" << kPolicySubdirectory << "/*.pgm`\n\n"
        << "Each file is a plain PGM (`P2`), the text form of a standard grayscale image format. "
           "Open it in any text editor to read the policy values:\n\n"
        << "```text\n"
        << "P2          <- format: plain PGM\n"
        << map_.width << " " << map_.height << "      <- width (cells per row) and height (rows)\n"
        << int{kMaxPolicyValue} << "           <- largest possible value\n"
        << "3 3 3 ... 3 <- map row 0: " << map_.width << " values, left to right\n"
        << "...         <- " << map_.height << " rows in total, top to bottom\n"
        << "```\n\n"
        << "Each number is the policy value of one cell. Image viewers open the file too and show "
           "it in gray, from black (0) to white ("
        << int{kMaxPolicyValue}
        << "); the matching view shows it in color. Image programs such as Pillow scale the "
           "values to 0-255 when they load the file (Pillow gives 0, 64, 128, 191 and 255), so "
           "read the policy numbers from the text, not from an image program. Each row is one "
           "line, longer than the 70 characters the PGM format recommends for text files; "
           "readers such as Pillow accept that.\n\n"
        << "To read the values in a script run from this directory:\n\n"
        << "```python\nrow, col = 0, 0  # the cell to read\n"
        << "with open(\"" << kPolicySubdirectory << "/policy_000001.pgm\") as f:\n"
        << "    numbers = f.read().split()\n"
        << "values = [int(n) for n in numbers[4:]]  # skip P2, width, height and maxval\n"
        << "policy = values[row * " << width << " + col]  # cell (row, col)\n```\n\n"
        << "## Views: `" << kViewSubdirectory << "/*.png`\n\n"
        << "Each view is an indexed-color PNG at the source size, " << source_width_ << "x"
        << source_height_
        << ". Every pixel stores the policy value of the cell that covers it, "
           "and the palette gives it the color in the table above. Any image viewer shows the "
           "colors; a script reading the pixel indexes gets the policy values back, for example "
           "`PIL.Image.open(path).getpixel((x, y))`.\n\n"
        << "## frames.jsonl\n\n"
        << "| Field | Meaning |\n| --- | --- |\n"
        << "| `frame_id` | 1-based processed frame number; equals the source frame number unless "
           "the video loops (`--repeat true`) |\n"
        << "| `capture_timestamp_ns` | Capture time of the source frame, in nanoseconds on the "
           "application's clock, as the policy map carries it; `null` if the map carries none |\n"
        << "| `file` | The raw map, relative to this directory |\n"
        << "| `view` | The view, relative to this directory |\n"
        << "| `counts` | Number of cells with each policy; they add up to " << cells << " |\n";
    out.close();  // flush now so a write error is reported below
    if (!out) {
      throw holoscan::RuntimeError{holoscan::ErrorCode::kFailure, "cannot write " + path.string()};
    }
  }

  holoscan::expected<void, holoscan::Error> dump(
      std::uint64_t frame, const holoscan::TimePoint& capture_time,
      const std::vector<std::uint8_t>& values,
      const std::array<std::size_t, kMaxPolicyValue + 1U>& counts) {
    auto failed = [frame](const std::string& reason) -> holoscan::expected<void, holoscan::Error> {
      std::string message = std::string(kErrorPrefix) +
                            "failed to write the policy dump for frame " + std::to_string(frame) +
                            ": " + reason;
      HOLOSCAN_LOG_ERROR("{}", message);
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kFailure, std::move(message)});
    };
    std::array<char, 48> name{};
    std::snprintf(name.data(), name.size(), "%s/policy_%06llu.pgm", kPolicySubdirectory,
                  static_cast<unsigned long long>(frame));  // NOLINT(runtime/int)
    std::array<char, 48> view_name{};
    std::snprintf(view_name.data(), view_name.size(), "%s/view_%06llu.png", kViewSubdirectory,
                  static_cast<unsigned long long>(frame));  // NOLINT(runtime/int)
    // Plain PGM: "P2", the size and the maxval on three header lines, then one map row per line,
    // so a text editor shows the policy values. Maxval kMaxPolicyValue makes image viewers show
    // 0 as black and kMaxPolicyValue as white.
    const auto pgm_path = dump_directory_ / name.data();
    std::ofstream pgm(pgm_path, std::ios::trunc);
    pgm << "P2\n" << map_.width << ' ' << map_.height << '\n' << int{kMaxPolicyValue} << '\n';
    for (std::size_t row = 0; row < map_.height; ++row) {
      for (std::size_t column = 0; column < map_.width; ++column) {
        pgm << (column ? " " : "") << int{values[row * map_.width + column]};
      }
      pgm << '\n';
    }
    pgm.close();  // closing flushes; a write error surfaces here, not in the destructor
    if (!pgm) return failed("cannot write " + pgm_path.string());
    if (auto written = write_policy_view_png(dump_directory_ / view_name.data(), values, map_.width,
                                             map_.height, source_width_, source_height_);
        !written) {
      return failed(written.error().message);
    }
    // Listed only once both files are complete, so every line names files that exist.
    frames_ << "{\"frame_id\": " << frame << ", \"capture_timestamp_ns\": ";
    if (capture_time.valid()) {
      frames_ << capture_time.timestamp_ns;
    } else {
      frames_ << "null";
    }
    frames_ << ", \"file\": \"" << name.data() << "\", \"view\": \"" << view_name.data()
            << "\", \"counts\": {";
    for (std::size_t i = 0; i <= kMaxPolicyValue; ++i) {
      frames_ << (i ? ", " : "") << '"' << kPolicyNames[i] << "\": " << counts[i];
    }
    frames_ << "}}\n";
    frames_.flush();
    if (!frames_) return failed("cannot write " + (dump_directory_ / "frames.jsonl").string());
    return {};
  }

  // Every error message compute() returns starts with this, as the other operators' do.
  static constexpr const char* kErrorPrefix = "CaePolicySinkOp: ";
  static constexpr const char* kPolicySubdirectory = "policy";
  static constexpr const char* kViewSubdirectory = "view";

  std::shared_ptr<RunProgress> progress_;
  std::string use_case_;
  PolicyMapDescription map_;
  std::size_t cells_;
  std::filesystem::path dump_directory_;  // empty: no dump
  std::uint32_t source_width_;
  std::uint32_t source_height_;
  std::uint64_t next_frame_{1U};
  std::ofstream frames_;
};

}  // namespace context_aware_encoding
