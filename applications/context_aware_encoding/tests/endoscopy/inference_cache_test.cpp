// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of the TensorRT engine cache: the cache file name (model content, GPU, build
// options, TensorRT runtime version), file reading with its failure reasons, and atomic writing.
// Needs the TensorRT libraries but no GPU: the device properties are made up.

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

// Test seam: the TensorRT runtime version cache_filename() reads; unset, the loaded library's.
// Every TensorRT header is included above, so the macro below renames only the production call.
namespace {
std::optional<std::int32_t> runtime_version_override;
}  // namespace
std::int32_t cae_test_infer_lib_version() noexcept {
  return runtime_version_override ? *runtime_version_override : getInferLibVersion();
}
#define getInferLibVersion cae_test_infer_lib_version

// Exercise the production cache code in the same translation unit, keeping its
// implementation details private to the application.
#include "use_cases/endoscopy/inference/lstm_inference_v5.cpp"  // NOLINT(build/include)

#undef getInferLibVersion

namespace {

using context_aware_encoding::cache_filename;
using context_aware_encoding::LstmInferenceParams;
using context_aware_encoding::model_content_fingerprint;
using context_aware_encoding::model_fingerprint;
using context_aware_encoding::read_binary;
using context_aware_encoding::read_model;
using context_aware_encoding::write_binary;

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

/// action must throw a std::runtime_error whose message contains text.
template <typename Action>
void require_runtime_error(Action&& action, const std::string& text, const std::string& what) {
  try {
    action();
  } catch (const std::runtime_error& error) {
    require(std::string_view(error.what()).find(text) != std::string_view::npos,
            what + ": unexpected error \"" + error.what() + "\", expected \"" + text + "\"");
    return;
  }
  throw std::runtime_error(what + ": no error");
}

void test_cache_identity(const std::filesystem::path& directory) {
  LstmInferenceParams params{.model_path = (directory / "model.onnx").string()};
  auto write_model = [&](std::string_view content) {
    std::ofstream output(params.model_path, std::ios::binary | std::ios::trunc);
    output << content;
  };
  cudaDeviceProp device{};
  device.major = 12;
  device.minor = 1;
  device.multiProcessorCount = 48;
  std::snprintf(device.name, sizeof(device.name), "%s", "first GPU");
  write_model("model A");
  const auto initial = cache_filename(params, device);
  require(initial == cache_filename(params, device), "unchanged cache identity must be stable");
  write_model("model B");
  require(initial != cache_filename(params, device),
          "replacing a same-size ONNX model must invalidate its cached engine");
  write_model("model A");
  params.enable_fp16 = true;
  require(initial != cache_filename(params, device), "FP16 changes must invalidate cache");
  params.enable_fp16 = false;
  params.max_workspace_size /= 2U;
  require(initial != cache_filename(params, device), "workspace changes must invalidate cache");
  params.max_workspace_size *= 2U;
  std::snprintf(device.name, sizeof(device.name), "%s", "second GPU");
  require(initial != cache_filename(params, device),
          "different GPU models with equal compute capability and SM count must not share cache");
  std::snprintf(device.name, sizeof(device.name), "%s", "first GPU");

  // The operator passes the fingerprint of the bytes it parses; it must name the same file as
  // reading the model here, and a different fingerprint a different file.
  const std::uint64_t hash = model_fingerprint(read_model(params.model_path));
  require(cache_filename(params, device, hash) == initial,
          "the fingerprint argument must give the name of the model file's content");
  require(cache_filename(params, device, hash + 1U) != initial,
          "a different model fingerprint must give a different name");

#if defined(NV_TENSORRT_VERSION)
  // A runtime equal to the headers keeps the historical name, so existing caches stay valid; any
  // other runtime version adds a suffix, because an engine is valid only for the TensorRT that
  // built it.
  const std::string ending = "_ws" + std::to_string(params.max_workspace_size) + ".engine";
  runtime_version_override = static_cast<std::int32_t>(NV_TENSORRT_VERSION);
  const std::string same = cache_filename(params, device, hash);
  require(same.ends_with(ending),
          "a runtime equal to the headers must not change the name: " + same);
  const std::int32_t other_version = static_cast<std::int32_t>(NV_TENSORRT_VERSION) + 1;
  runtime_version_override = other_version;
  const std::string other = cache_filename(params, device, hash);
  const std::string stem = same.substr(0U, same.size() - std::string_view(".engine").size());
  require(other == stem + "_rt" + std::to_string(other_version) + ".engine",
          "another runtime version must add its suffix: " + other + " (headers: " + same + ")");
  runtime_version_override.reset();
  if (getInferLibVersion() == static_cast<std::int32_t>(NV_TENSORRT_VERSION)) {
    require(initial == same,
            "the loaded TensorRT matches its headers, so the name must not change");
  }
#endif

  // Without the fingerprint the model is read here; a missing model is an error naming it.
  params.model_path = (directory / "missing.onnx").string();
  require_runtime_error(
      [&] { (void)cache_filename(params, device); },
      "cannot read LSTM ONNX model " + params.model_path + ": " + std::strerror(ENOENT),
      "cache name of a missing model");
}

// A length-delimited protobuf field. The tests keep field numbers below 16 and payloads below 128
// bytes, so the tag and the length are one byte each.
std::string proto_field(unsigned number, std::string_view payload) {
  require(number < 16U && payload.size() < 128U, "proto_field: one-byte tag and length only");
  std::string field{static_cast<char>((number << 3U) | 2U), static_cast<char>(payload.size())};
  return field.append(payload);
}

// A minimal ModelProto: ir_version 8 and a graph with one FLOAT initializer that holds its data
// inline (no location) or in the external file location (data_location EXTERNAL).
std::string onnx_model(std::optional<std::string_view> location) {
  const std::string data_type{'\x10', '\x01'};  // TensorProto.data_type (2) = FLOAT
  std::string tensor = data_type;
  if (location) {
    tensor += proto_field(13U, proto_field(1U, "location") + proto_field(2U, *location));
    tensor.append({'\x70', '\x01'});  // TensorProto.data_location (14) = EXTERNAL
  } else {
    tensor += proto_field(9U, std::string_view("\0\0\x80\x3f", 4U));  // raw_data: 1.0F
  }
  const std::string ir_version{'\x08', '\x08'};  // ModelProto.ir_version (1) = 8
  // ModelProto.graph (7) holding GraphProto.initializer (5).
  return ir_version + proto_field(7U, proto_field(5U, tensor));
}

void test_external_data(const std::filesystem::path& directory) {
  LstmInferenceParams params{.model_path = (directory / "model.onnx").string()};
  const auto write_file = [](const std::filesystem::path& path, std::string_view content) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output << content;
  };
  cudaDeviceProp device{};
  device.major = 12;
  device.minor = 1;
  device.multiProcessorCount = 48;
  std::snprintf(device.name, sizeof(device.name), "%s", "first GPU");
#if defined(NV_TENSORRT_VERSION)
  runtime_version_override = static_cast<std::int32_t>(NV_TENSORRT_VERSION);
#endif

  // A model without external data keeps the name of its bytes alone, in the existing format.
  const std::string inline_model = onnx_model(std::nullopt);
  write_file(params.model_path, inline_model);
  const auto fnv1a = [](std::string_view bytes) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const unsigned char byte : bytes) {
      hash = (hash ^ byte) * 1099511628211ULL;
    }
    return hash;
  };
  std::ostringstream expected;
  expected << "model_model" << std::hex << fnv1a(inline_model) << "_gpu" << fnv1a("first GPU")
           << std::dec << "_sm121_n48_trt" << NV_TENSORRT_MAJOR << '.' << NV_TENSORRT_MINOR << '.'
           << NV_TENSORRT_PATCH << '.' << NV_TENSORRT_BUILD << "_fp32_ws"
           << params.max_workspace_size << ".engine";
  require(cache_filename(params, device) == expected.str(),
          "a model without external data must keep its name: " + cache_filename(params, device) +
              " (expected " + expected.str() + ")");

  // The external data file is part of the identity: changing its contents changes the name.
  write_file(params.model_path, onnx_model("w.bin"));
  write_file(directory / "w.bin", "weights A");
  const auto first = cache_filename(params, device);
  require(first == cache_filename(params, device),
          "an unchanged external data file must keep the name");
  write_file(directory / "w.bin", "weights B");
  const auto second = cache_filename(params, device);
  require(first != second, "changing an external data file must invalidate the cached engine");
  const std::vector<char> model = read_model(params.model_path);
  const std::uint64_t hash = model_content_fingerprint(model, params.model_path);
  require(hash != model_fingerprint(model) && cache_filename(params, device, hash) == second,
          "the operator's fingerprint must cover the external data file");
  runtime_version_override.reset();

  // Missing and unsafe locations, and a malformed model, are errors naming the path.
  write_file(params.model_path, onnx_model("missing.bin"));
  require_runtime_error([&] { (void)cache_filename(params, device); },
                        "cannot read external data " + (directory / "missing.bin").string() +
                            " of LSTM ONNX model " + params.model_path + ": " +
                            std::strerror(ENOENT),
                        "a missing external data file");
  for (const std::string_view location : {"../w.bin", "data/../../w.bin", "/tmp/w.bin"}) {
    write_file(params.model_path, onnx_model(location));
    require_runtime_error([&] { (void)cache_filename(params, device); },
                          "unsafe external data location \"" + std::string(location) +
                              "\" in LSTM ONNX model " + params.model_path,
                          "the external data location " + std::string(location));
  }
  const std::string truncated = onnx_model("w.bin");
  write_file(params.model_path, std::string_view(truncated).substr(0U, truncated.size() - 1U));
  require_runtime_error([&] { (void)cache_filename(params, device); },
                        "malformed LSTM ONNX model " + params.model_path + ": ",
                        "a truncated model");
}

void test_read_binary(const std::filesystem::path& directory) {
  std::vector<char> bytes{'x'};
  std::string reason;
  require(!read_binary(directory / "missing.engine", bytes, &reason) && bytes.empty() &&
              reason == std::strerror(ENOENT),
          "a missing file: false, no bytes and the errno text, got \"" + reason + "\"");
  {
    const std::ofstream empty(directory / "empty.engine", std::ios::binary | std::ios::trunc);
  }
  bytes = {'x'};
  require(!read_binary(directory / "empty.engine", bytes, &reason) && bytes.empty() &&
              reason == "empty file",
          "an empty file: false, no bytes and \"empty file\", got \"" + reason + "\"");
  bytes = {'x'};
  require(
      !read_binary(directory, bytes, &reason) && bytes.empty() && reason == "not a regular file",
      "a directory: false, no bytes and \"not a regular file\", got \"" + reason + "\"");
  require(!read_binary(directory / "missing.engine", bytes), "the reason is optional");
  const std::string missing_model = (directory / "missing.onnx").string();
  require_runtime_error(
      [&] { (void)read_model(missing_model); },
      "cannot read LSTM ONNX model " + missing_model + ": " + std::strerror(ENOENT),
      "reading a missing model");
}

void test_write_binary(const std::filesystem::path& directory) {
  const auto cache = directory / "test.engine";
  write_binary(cache, "first", 5U);
  write_binary(cache, "replacement", 11U);
  std::vector<char> content;
  require(
      read_binary(cache, content) && std::string(content.begin(), content.end()) == "replacement",
      "atomic cache replacement must publish the entire new engine");
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    require(entry.path().filename().string().find(".tmp.") == std::string::npos,
            "successful cache writes must remove their temporary files");
  }
  // A cache that cannot be created is an error naming the temporary; nothing is left behind.
  const auto unreachable = directory / "no-such-directory" / "test.engine";
  require_runtime_error(
      [&] { write_binary(unreachable, "data", 4U); },
      "cannot create TensorRT engine cache temporary " + unreachable.string() + ".tmp.",
      "writing into a missing directory");
  require(!std::filesystem::exists(directory / "no-such-directory"),
          "a failed cache write must not create anything");
}

void run() {
  const auto directory =
      std::filesystem::temp_directory_path() / ("endoscopy-cache-test-" + std::to_string(getpid()));
  std::filesystem::create_directory(directory);
  struct Cleanup {
    std::filesystem::path directory;
    ~Cleanup() {
      std::error_code ignored;
      std::filesystem::remove_all(directory, ignored);
    }
  } cleanup{directory};
  test_cache_identity(directory);
  test_external_data(directory);
  test_read_binary(directory);
  test_write_binary(directory);
}

}  // namespace

int main() {
  // run() owns the temporary directory, so it is removed before a failure is reported.
  try {
    run();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "inference cache tests passed\n";
  return 0;
}
