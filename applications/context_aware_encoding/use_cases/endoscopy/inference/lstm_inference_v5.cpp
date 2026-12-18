/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "use_cases/endoscopy/inference/lstm_inference_v5.hpp"

#include <NvInferPlugin.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <holoscan/core/sample.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/logger/logger.hpp>
#include <holoscan/time/time_point.hpp>

namespace context_aware_encoding {
namespace {

constexpr std::string_view kInputVideo{"data_ph:0"};
constexpr std::string_view kInputCell{"cellstate_ph:0"};
constexpr std::string_view kInputHidden{"hiddenstate_ph:0"};
constexpr std::string_view kOutputCell{"Model/net_states:0"};
constexpr std::string_view kOutputHidden{"Model/net_hidden:0"};
constexpr std::string_view kOutputProbs{"probs:0"};
constexpr std::string_view kOutputCoords{"Localize/scaled_coords:0"};
constexpr std::string_view kOutputMasks{"Localize_1/binary_masks:0"};

// Geometry of tool_loc_convlstm.onnx. The video input is one NHWC RGB frame, the recurrent
// states are NHWC [1, kMaskHeight, kMaskWidth, kClassCount], the probabilities are
// [1, kClassCount], the coordinates [1, kClassCount, 2] and the masks are NCHW
// [1, kClassCount, kMaskHeight, kMaskWidth].
constexpr std::size_t kClassCount = 7U;
constexpr std::size_t kMaskHeight = 60U;
constexpr std::size_t kMaskWidth = 107U;
constexpr std::size_t kCoordinateCount = 2U;
constexpr std::size_t kStateElements = kMaskHeight * kMaskWidth * kClassCount;
constexpr std::size_t kStateBytes = kStateElements * sizeof(float);
constexpr std::size_t kProbsBytes = kClassCount * sizeof(float);
constexpr std::size_t kCoordsBytes = kClassCount * kCoordinateCount * sizeof(float);
constexpr std::size_t kMaskBytes = kClassCount * kMaskHeight * kMaskWidth * sizeof(float);

constexpr std::int64_t kClasses = kClassCount;
using Shape4 = std::array<std::int64_t, 4>;
constexpr Shape4 kVideoShape{1, kModelInputHeight, kModelInputWidth, kModelInputChannels};
constexpr Shape4 kStateShape{1, kMaskHeight, kMaskWidth, kClasses};
constexpr std::array<std::int64_t, 2> kProbsShape{1, kClasses};
constexpr std::array<std::int64_t, 3> kCoordsShape{1, kClasses, kCoordinateCount};
constexpr Shape4 kMasksShape{1, kClasses, kMaskHeight, kMaskWidth};

[[nodiscard]] nvinfer1::Dims4 dims4(const std::array<std::int64_t, 4>& shape) noexcept {
  return nvinfer1::Dims4(shape[0], shape[1], shape[2], shape[3]);
}

[[nodiscard]] holoscan::Error cuda_error(cudaError_t error, std::string_view operation) {
  return holoscan::Error{holoscan::ErrorCode::kFailure,
                         std::string(operation) + ": " + cudaGetErrorString(error)};
}

template <typename T>
void destroy_trt(T*& object) noexcept {
  delete object;
  object = nullptr;
}

[[nodiscard]] std::string errno_text(int error_number) { return std::strerror(error_number); }

// Reads a whole regular file into bytes with one buffer sized from fstat. On failure returns
// false with bytes empty and, when reason is not null, stores why: the errno text (for example
// for a missing file), "not a regular file", "empty file" or "short read: ...".
[[nodiscard]] bool read_binary(const std::filesystem::path& path, std::vector<char>& bytes,
                               std::string* reason = nullptr) {
  bytes.clear();
  const auto fail = [&](std::string why) {
    bytes.clear();
    if (reason != nullptr) {
      *reason = std::move(why);
    }
    return false;
  };
  const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (descriptor < 0) {
    return fail(errno_text(errno));
  }
  struct Closer {
    int descriptor;
    ~Closer() { (void)::close(descriptor); }
  } closer{descriptor};
  struct stat status{};
  if (::fstat(descriptor, &status) != 0) {
    return fail(errno_text(errno));
  }
  if (!S_ISREG(status.st_mode)) {
    return fail("not a regular file");
  }
  if (status.st_size <= 0) {
    return fail("empty file");
  }
  bytes.resize(static_cast<std::size_t>(status.st_size));
  std::size_t offset = 0U;
  while (offset < bytes.size()) {
    const ssize_t got = ::read(descriptor, bytes.data() + offset, bytes.size() - offset);
    if (got < 0 && errno == EINTR) {
      continue;
    }
    if (got < 0) {
      return fail(errno_text(errno));
    }
    if (got == 0) {
      return fail("short read: " + std::to_string(offset) + " of " + std::to_string(bytes.size()) +
                  " bytes");
    }
    offset += static_cast<std::size_t>(got);
  }
  return true;
}

[[nodiscard]] std::vector<char> read_model(const std::string& model_path) {
  std::vector<char> model;
  std::string reason;
  if (!read_binary(model_path, model, &reason)) {
    throw std::runtime_error("cannot read LSTM ONNX model " + model_path + ": " + reason);
  }
  return model;
}

// Deterministic content fingerprint for cache invalidation, not a security primitive.
[[nodiscard]] std::uint64_t model_fingerprint(std::span<const char> model) noexcept {
  std::uint64_t hash = 14695981039346656037ULL;
  for (const char byte : model) {
    hash = (hash ^ static_cast<unsigned char>(byte)) * 1099511628211ULL;
  }
  return hash;
}

// A bounds-checked reader of the protobuf wire format, enough to find the external data of an
// ONNX model. Malformed input throws std::invalid_argument. A known field with an unexpected wire
// type is skipped, as protobuf skips it as an unknown field.
constexpr std::uint32_t kWireVarint = 0U;
constexpr std::uint32_t kWireLengthDelimited = 2U;
constexpr int kMaxProtoDepth = 100;  // the protobuf library's default recursion limit

struct ProtoField {
  std::uint32_t number = 0U;
  std::uint32_t wire_type = 0U;
  std::uint64_t value = 0U;     // varint fields
  std::span<const char> bytes;  // length-delimited fields
};

class ProtoCursor final {
 public:
  explicit ProtoCursor(std::span<const char> bytes) noexcept : bytes_(bytes) {}

  // Reads the next field; false at the end of the message.
  [[nodiscard]] bool next(ProtoField& field) {
    if (offset_ == bytes_.size()) {
      return false;
    }
    const std::uint64_t tag = varint();
    if ((tag >> 3U) == 0U || (tag >> 3U) > 0x1FFFFFFFU) {
      throw std::invalid_argument("invalid field number at byte " + std::to_string(offset_));
    }
    field.number = static_cast<std::uint32_t>(tag >> 3U);
    field.wire_type = static_cast<std::uint32_t>(tag & 7U);
    switch (field.wire_type) {
      case kWireVarint:
        field.value = varint();
        break;
      case 1U:  // fixed64
        skip(8U);
        break;
      case kWireLengthDelimited: {
        const std::uint64_t length = varint();
        if (length > bytes_.size() - offset_) {
          throw std::invalid_argument("field " + std::to_string(field.number) + " overruns its " +
                                      "message at byte " + std::to_string(offset_));
        }
        field.bytes = bytes_.subspan(offset_, static_cast<std::size_t>(length));
        offset_ += static_cast<std::size_t>(length);
        break;
      }
      case 5U:  // fixed32
        skip(4U);
        break;
      default:
        throw std::invalid_argument("unsupported wire type " + std::to_string(field.wire_type) +
                                    " of field " + std::to_string(field.number));
    }
    return true;
  }

 private:
  [[nodiscard]] std::uint64_t varint() {
    std::uint64_t value = 0U;
    for (unsigned shift = 0U; shift < 64U; shift += 7U) {
      if (offset_ == bytes_.size()) {
        throw std::invalid_argument("truncated varint at byte " + std::to_string(offset_));
      }
      const auto byte = static_cast<unsigned char>(bytes_[offset_++]);
      value |= static_cast<std::uint64_t>(byte & 0x7FU) << shift;
      if ((byte & 0x80U) == 0U) {
        return value;
      }
    }
    throw std::invalid_argument("varint longer than 10 bytes before byte " +
                                std::to_string(offset_));
  }

  void skip(std::size_t count) {
    if (count > bytes_.size() - offset_) {
      throw std::invalid_argument("truncated fixed-size field at byte " + std::to_string(offset_));
    }
    offset_ += count;
  }

  std::span<const char> bytes_;
  std::size_t offset_ = 0U;
};

void check_proto_depth(int depth) {
  if (depth > kMaxProtoDepth) {
    throw std::invalid_argument("messages nested deeper than " + std::to_string(kMaxProtoDepth) +
                                " levels");
  }
}

// Calls visit(number, payload) for each length-delimited field of a message nested depth levels.
template <typename Visit>
void for_each_message_field(std::span<const char> bytes, int depth, Visit&& visit) {
  check_proto_depth(depth);
  ProtoCursor cursor{bytes};
  ProtoField field;
  while (cursor.next(field)) {
    if (field.wire_type == kWireLengthDelimited) {
      visit(field.number, field.bytes);
    }
  }
}

// The scan_* functions follow the field numbers of onnx.proto and append to locations the
// "location" of every tensor stored in an external file.
void scan_graph(std::span<const char> bytes, int depth, std::vector<std::string>& locations);

void scan_tensor(std::span<const char> bytes, int depth, std::vector<std::string>& locations) {
  constexpr std::uint64_t kExternal = 1U;  // TensorProto.DataLocation.EXTERNAL
  check_proto_depth(depth);
  std::uint64_t data_location = 0U;
  std::optional<std::string> location;
  ProtoCursor cursor{bytes};
  ProtoField field;
  while (cursor.next(field)) {
    if (field.number == 14U && field.wire_type == kWireVarint) {  // data_location
      data_location = field.value;
    } else if (field.number == 13U && field.wire_type == kWireLengthDelimited) {  // external_data
      std::string key;  // StringStringEntryProto: key = 1, value = 2
      std::string value;
      for_each_message_field(field.bytes, depth + 1, [&](std::uint32_t number, auto payload) {
        if (number == 1U) {
          key.assign(payload.begin(), payload.end());
        } else if (number == 2U) {
          value.assign(payload.begin(), payload.end());
        }
      });
      if (key == "location") {
        location = std::move(value);
      }
    }
  }
  if (data_location == kExternal) {
    if (!location) {
      throw std::invalid_argument("a tensor stored in external data has no location");
    }
    locations.push_back(std::move(*location));
  }
}

void scan_sparse_tensor(std::span<const char> bytes, int depth,
                        std::vector<std::string>& locations) {
  for_each_message_field(bytes, depth, [&](std::uint32_t number, auto payload) {
    if (number == 1U || number == 2U) {  // values, indices
      scan_tensor(payload, depth + 1, locations);
    }
  });
}

void scan_node(std::span<const char> bytes, int depth, std::vector<std::string>& locations) {
  for_each_message_field(bytes, depth, [&](std::uint32_t number, auto attribute) {
    if (number != 5U) {  // NodeProto.attribute
      return;
    }
    for_each_message_field(attribute, depth + 1, [&](std::uint32_t field, auto payload) {
      if (field == 5U || field == 10U) {  // t, tensors
        scan_tensor(payload, depth + 2, locations);
      } else if (field == 6U || field == 11U) {  // g, graphs
        scan_graph(payload, depth + 2, locations);
      } else if (field == 22U || field == 23U) {  // sparse_tensor, sparse_tensors
        scan_sparse_tensor(payload, depth + 2, locations);
      }
    });
  });
}

void scan_graph(std::span<const char> bytes, int depth, std::vector<std::string>& locations) {
  for_each_message_field(bytes, depth, [&](std::uint32_t number, auto payload) {
    if (number == 1U) {  // node
      scan_node(payload, depth + 1, locations);
    } else if (number == 5U) {  // initializer
      scan_tensor(payload, depth + 1, locations);
    } else if (number == 15U) {  // sparse_initializer
      scan_sparse_tensor(payload, depth + 1, locations);
    }
  });
}

void scan_model(std::span<const char> bytes, std::vector<std::string>& locations) {
  for_each_message_field(bytes, 0, [&](std::uint32_t number, auto payload) {
    if (number == 7U) {  // ModelProto.graph
      scan_graph(payload, 1, locations);
    } else if (number == 25U) {  // ModelProto.functions; FunctionProto.node = 7
      for_each_message_field(payload, 1, [&](std::uint32_t field, auto node) {
        if (field == 7U) {
          scan_node(node, 2, locations);
        }
      });
    }
  });
}

// Fingerprint of what TensorRT reads to build the engine: the model bytes and, when the model
// keeps tensors in external data files, the location and contents of each file, in sorted location
// order. TensorRT resolves a location relative to the model's directory and rejects "..", so
// absolute locations and ".." components are rejected here too. A model without external data
// keeps model_fingerprint(model), so existing cache files stay valid.
[[nodiscard]] std::uint64_t model_content_fingerprint(std::span<const char> model,
                                                      const std::string& model_path) {
  std::vector<std::string> locations;
  try {
    scan_model(model, locations);
  } catch (const std::invalid_argument& error) {
    throw std::runtime_error("malformed LSTM ONNX model " + model_path + ": " + error.what());
  }
  std::uint64_t hash = model_fingerprint(model);
  const auto fold = [&hash](std::span<const char> bytes) {
    for (const char byte : bytes) {
      hash = (hash ^ static_cast<unsigned char>(byte)) * 1099511628211ULL;
    }
  };
  std::sort(locations.begin(), locations.end());
  locations.erase(std::unique(locations.begin(), locations.end()), locations.end());
  const std::filesystem::path directory = std::filesystem::path(model_path).parent_path();
  for (const std::string& location : locations) {
    const std::filesystem::path relative{location};
    bool unsafe = location.empty() || location.find('\0') != std::string::npos ||
                  relative.is_absolute() || relative.has_root_path();
    for (const auto& component : relative) {
      unsafe = unsafe || component == "..";
    }
    if (unsafe) {
      throw std::runtime_error("unsafe external data location \"" + location +
                               "\" in LSTM ONNX model " + model_path +
                               ": it must be a relative path without \"..\"");
    }
    const std::filesystem::path file = directory / relative;
    std::vector<char> contents;
    std::string reason;
    if (!read_binary(file, contents, &reason) && reason != "empty file") {
      throw std::runtime_error("cannot read external data " + file.string() +
                               " of LSTM ONNX model " + model_path + ": " + reason);
    }
    // The location ends with a NUL and the contents follow their size, so no two different
    // (location, contents) sequences fold the same bytes.
    std::array<char, 8> size{};
    for (std::size_t index = 0U; index < size.size(); ++index) {
      size[index] = static_cast<char>((contents.size() >> (8U * index)) & 0xFFU);
    }
    fold(std::span<const char>(location.data(), location.size() + 1U));
    fold(size);
    fold(contents);
  }
  return hash;
}

// The cache file name identifies the model content, the GPU, the TensorRT headers the application
// was compiled with and the build options. When the TensorRT library loaded at run time reports a
// different version than those headers, the name also carries the runtime version, because an
// engine is valid only for the TensorRT that built it; when they agree the historical name is kept,
// so existing caches stay valid. The operator passes model_hash, the model_content_fingerprint() of
// the exact bytes it parses; without it the model file is read here.
[[nodiscard]] std::string cache_filename(const LstmInferenceParams& p,
                                         const cudaDeviceProp& properties,
                                         std::optional<std::uint64_t> model_hash = std::nullopt) {
  if (!model_hash) {
    model_hash = model_content_fingerprint(read_model(p.model_path), p.model_path);
  }
  std::uint64_t gpu = 14695981039346656037ULL;
  for (const unsigned char character : std::string_view{properties.name}) {
    gpu = (gpu ^ character) * 1099511628211ULL;
  }
  std::ostringstream name;
  name << std::filesystem::path(p.model_path).stem().string() << "_model" << std::hex << *model_hash
       << "_gpu" << gpu << std::dec << "_sm" << properties.major << properties.minor << "_n"
       << properties.multiProcessorCount << "_trt" << NV_TENSORRT_MAJOR << '.' << NV_TENSORRT_MINOR
       << '.' << NV_TENSORRT_PATCH << '.' << NV_TENSORRT_BUILD << "_fp" << (p.enable_fp16 ? 16 : 32)
       << "_ws" << p.max_workspace_size;
#if defined(NV_TENSORRT_VERSION)
  // getInferLibVersion() reports the loaded library in the NV_TENSORRT_VERSION encoding.
  if (const auto runtime_version = static_cast<std::int64_t>(getInferLibVersion());
      runtime_version != static_cast<std::int64_t>(NV_TENSORRT_VERSION)) {
    name << "_rt" << runtime_version;
  }
#endif
  name << ".engine";
  return name.str();
}

// Publishes bytes at path. The temporary is created exclusively with mode 0644 (reduced by the
// process umask), written, flushed to storage with fsync and renamed over path, so other app
// instances sharing the cache directory never observe a partial engine. Any failure removes the
// temporary and throws std::runtime_error naming the file and the reason.
void write_binary(const std::filesystem::path& path, const void* data, std::size_t bytes) {
  constexpr int kAttempts = 16;
  constexpr mode_t kMode = S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH;
  std::random_device entropy;
  std::string temporary;
  int descriptor = -1;
  int open_error = 0;
  for (int attempt = 0; attempt < kAttempts && descriptor < 0; ++attempt) {
    std::ostringstream name;
    name << path.string() << ".tmp." << ::getpid() << '.' << std::hex << entropy();
    temporary = name.str();
    descriptor = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, kMode);
    open_error = descriptor < 0 ? errno : 0;
    if (descriptor < 0 && open_error != EEXIST) {
      break;
    }
  }
  if (descriptor < 0) {
    throw std::runtime_error("cannot create TensorRT engine cache temporary " + temporary + ": " +
                             errno_text(open_error));
  }
  bool open = true;
  try {
    const auto fail = [&](std::string_view action, const std::string& reason) {
      throw std::runtime_error("cannot " + std::string(action) + " TensorRT engine cache " +
                               temporary + ": " + reason);
    };
    const auto* cursor = static_cast<const char*>(data);
    while (bytes != 0) {
      const ssize_t written = ::write(descriptor, cursor, bytes);
      if (written < 0 && errno == EINTR) {
        continue;
      }
      if (written < 0) {
        fail("write", errno_text(errno));
      }
      if (written == 0) {
        fail("write", "no bytes were written");
      }
      cursor += written;
      bytes -= static_cast<std::size_t>(written);
    }
    if (::fsync(descriptor) != 0) {
      fail("sync", errno_text(errno));
    }
    open = false;
    if (::close(descriptor) != 0) {
      fail("close", errno_text(errno));
    }
    std::error_code ec;
    std::filesystem::rename(temporary, path, ec);
    if (ec) {
      throw std::runtime_error("cannot rename TensorRT engine cache " + temporary + " to " +
                               path.string() + ": " + ec.message());
    }
  } catch (...) {
    if (open) {
      (void)::close(descriptor);
    }
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    throw;
  }
}

// Some TensorRT builders, for example 10.13, install SIGINT and SIGTERM handlers
// for the engine build and do not restore the previous sa_mask and sa_flags.
// A managed Holoscan run reports that drift as RUNTIME_MANAGED_SIGNAL_RESTORE_FAILED.
// The managed signal mask keeps the two signals blocked, thus the temporary
// handlers never run. Restore the exact dispositions when TensorRT work is done.
//
// The guard uses the rt_sigaction system call directly and keeps the kernel
// structure as opaque bytes. The glibc sigaction() wrapper adds SA_RESTORER on
// x86_64, which is also a change from the initial disposition.
class SignalDispositionGuard final {
 public:
  SignalDispositionGuard() noexcept {
    for (std::size_t index = 0; index < kSignals.size(); ++index) {
      saved_[index] = read(kSignals[index], actions_[index]);
    }
  }
  ~SignalDispositionGuard() {
    for (std::size_t index = 0; index < kSignals.size(); ++index) {
      KernelAction current{};
      if (saved_[index] && read(kSignals[index], current) && current != actions_[index]) {
        (void)::syscall(SYS_rt_sigaction, kSignals[index], actions_[index].data(), nullptr,
                        kKernelSignalSetBytes);
      }
    }
  }
  SignalDispositionGuard(const SignalDispositionGuard&) = delete;
  SignalDispositionGuard& operator=(const SignalDispositionGuard&) = delete;

 private:
  // The kernel sigaction structure is at most four 8-byte fields on 64-bit Linux.
  using KernelAction = std::array<std::uint64_t, 8>;
  static constexpr std::size_t kKernelSignalSetBytes = 8U;
  static constexpr std::array<int, 2> kSignals{SIGINT, SIGTERM};

  [[nodiscard]] static bool read(int signal, KernelAction& action) noexcept {
    action.fill(0U);
    return ::syscall(SYS_rt_sigaction, signal, nullptr, action.data(), kKernelSignalSetBytes) == 0;
  }

  std::array<KernelAction, 2> actions_{};
  std::array<bool, 2> saved_{};
};

void validate_engine(nvinfer1::ICudaEngine& engine) {
  struct Binding {
    std::string_view name;
    nvinfer1::TensorIOMode mode;
    std::span<const std::int64_t> shape;
  };
  const std::array<Binding, 8> bindings{{
      {kInputVideo, nvinfer1::TensorIOMode::kINPUT, kVideoShape},
      {kInputCell, nvinfer1::TensorIOMode::kINPUT, kStateShape},
      {kInputHidden, nvinfer1::TensorIOMode::kINPUT, kStateShape},
      {kOutputCell, nvinfer1::TensorIOMode::kOUTPUT, kStateShape},
      {kOutputHidden, nvinfer1::TensorIOMode::kOUTPUT, kStateShape},
      {kOutputProbs, nvinfer1::TensorIOMode::kOUTPUT, kProbsShape},
      {kOutputCoords, nvinfer1::TensorIOMode::kOUTPUT, kCoordsShape},
      {kOutputMasks, nvinfer1::TensorIOMode::kOUTPUT, kMasksShape},
  }};
  if (engine.getNbIOTensors() != static_cast<int>(bindings.size())) {
    throw std::runtime_error("LSTM engine must have exactly three inputs and five outputs");
  }
  for (const auto& binding : bindings) {
    const char* name = binding.name.data();
    if (engine.getTensorIOMode(name) != binding.mode ||
        engine.getTensorDataType(name) != nvinfer1::DataType::kFLOAT ||
        engine.getTensorLocation(name) != nvinfer1::TensorLocation::kDEVICE ||
        engine.getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR) {
      throw std::runtime_error("incompatible TensorRT LSTM binding: " + std::string(name));
    }
    const auto dimensions = engine.getTensorShape(name);
    if (dimensions.nbDims != static_cast<int>(binding.shape.size())) {
      throw std::runtime_error("incompatible TensorRT LSTM rank: " + std::string(name));
    }
    for (int axis = 0; axis < dimensions.nbDims; ++axis) {
      if (dimensions.d[axis] != -1 && dimensions.d[axis] != binding.shape[axis]) {
        throw std::runtime_error("incompatible TensorRT LSTM shape: " + std::string(name));
      }
    }
  }
  std::unique_ptr<nvinfer1::IExecutionContext> validation{engine.createExecutionContext()};
  if (!validation) {
    throw std::runtime_error("failed to create TensorRT validation context");
  }
  for (const auto& binding : bindings) {
    const char* name = binding.name.data();
    if (binding.mode == nvinfer1::TensorIOMode::kINPUT) {
      nvinfer1::Dims dimensions{};
      dimensions.nbDims = static_cast<int>(binding.shape.size());
      std::copy(binding.shape.begin(), binding.shape.end(), dimensions.d);
      if (!validation->setInputShape(name, dimensions)) {
        throw std::runtime_error("incompatible TensorRT LSTM input shape: " + std::string(name));
      }
    }
  }
  for (const auto& binding : bindings) {
    const auto dimensions = validation->getTensorShape(binding.name.data());
    if (dimensions.nbDims != static_cast<int>(binding.shape.size()) ||
        !std::equal(binding.shape.begin(), binding.shape.end(), dimensions.d)) {
      throw std::runtime_error("incompatible TensorRT LSTM shape: " + std::string(binding.name));
    }
  }
}

}  // namespace

// Forwards TensorRT messages to the Holoscan logger. TensorRT INFO messages are frequent and
// low-level, so they are logged at debug level; warnings and errors keep their severity and
// verbose messages are dropped.
class LstmInferenceOp::Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) {
      HOLOSCAN_LOG_ERROR("TensorRT: {}", message);
    } else if (severity == Severity::kWARNING) {
      HOLOSCAN_LOG_WARN("TensorRT: {}", message);
    } else if (severity == Severity::kINFO) {
      HOLOSCAN_LOG_DEBUG("TensorRT: {}", message);
    }
  }
};

LstmInferenceOp::LstmInferenceOp() : logger_(std::make_unique<Logger>()) {}

LstmInferenceOp::~LstmInferenceOp() { release(); }

void LstmInferenceOp::setup(holoscan::OperatorSpec& spec) {
  const auto device_float = [](std::uint32_t rank) {
    return holoscan::TensorRepresentation{
        .memory_kind = holoscan::MemoryKind::kCudaDevice,
        .dtype = kFloat32,
        .rank = rank,
        .strides = holoscan::TensorStridePolicy::kContiguousOnly,
    };
  };
  spec.input(source_video, "source_video")
      .queue_depth(2U)
      .expects_tensor(holoscan::TensorInputSpec{.representation = device_float(4U)});
  spec.output(probs, "probs")
      .produces_tensor(holoscan::TensorOutputSpec{
          .representation = device_float(2U),
          .bounds = holoscan::tensor_bounds(kProbsBytes),
          .storage = holoscan::TensorOutputStorage::kRuntimePool,
      });
  spec.output(scaled_coords, "scaled_coords")
      .produces_tensor(holoscan::TensorOutputSpec{
          .representation = device_float(3U),
          .bounds = holoscan::tensor_bounds(kCoordsBytes),
          .storage = holoscan::TensorOutputStorage::kRuntimePool,
      });
  spec.output(binary_masks, "binary_masks")
      .produces_tensor(holoscan::TensorOutputSpec{
          .representation = device_float(4U),
          .bounds = holoscan::tensor_bounds(kMaskBytes),
          .storage = holoscan::TensorOutputStorage::kRuntimePool,
      });
}

holoscan::Contract LstmInferenceOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{source_video});
  return result;
}

std::string LstmInferenceOp::engine_cache_path(std::uint64_t model_hash) const {
  cudaDeviceProp properties{};
  int device = 0;
  if (const cudaError_t error = cudaGetDevice(&device); error != cudaSuccess) {
    throw std::runtime_error("failed to query the CUDA device for the TensorRT cache identity: " +
                             std::string(cudaGetErrorString(error)));
  }
  if (const cudaError_t error = cudaGetDeviceProperties(&properties, device);
      error != cudaSuccess) {
    throw std::runtime_error("failed to query the CUDA device for the TensorRT cache identity: " +
                             std::string(cudaGetErrorString(error)));
  }
  return (std::filesystem::path(params().engine_cache_dir) /
          cache_filename(params(), properties, model_hash))
      .string();
}

void LstmInferenceOp::load_or_build_engine() {
  const auto& p = params();
  if (p.engine_cache_dir.empty()) {
    throw std::runtime_error(
        "engine_cache_dir is empty; it must name the TensorRT engine cache "
        "directory");
  }
  std::error_code ec;
  if (!std::filesystem::is_regular_file(p.model_path, ec)) {
    throw std::runtime_error("LSTM ONNX model not found: " + p.model_path +
                             (ec ? ": " + ec.message() : std::string{}));
  }
#if NV_TENSORRT_MAJOR >= 11
  // TensorRT 11 removed BuilderFlag::kFP16. The model sets the tensor precision.
  // Reject the option before the cache lookup, thus a cached engine cannot hide it.
  if (p.enable_fp16) {
    throw std::runtime_error("enable_fp16 is not available with TensorRT 11 or later");
  }
#endif
  std::filesystem::create_directories(p.engine_cache_dir, ec);
  if (ec) {
    throw std::runtime_error("cannot create TensorRT engine cache directory " + p.engine_cache_dir +
                             ": " + ec.message());
  }

  // The plugin registry is process-wide and keeps the logger it is given, so the logger must live
  // as long as the process, not as long as this operator. It is intentionally never destroyed.
  static Logger* const plugin_logger = new Logger();
  if (!initLibNvInferPlugins(plugin_logger, "")) {
    throw std::runtime_error("failed to initialize TensorRT plugins");
  }
  // Read the model once: the cache key fingerprints, and the builder parses, the same bytes, so a
  // model replaced during start() cannot produce an engine cached under another model's key. The
  // key also covers the external data files the model references, which the parser reads itself.
  const std::vector<char> model = read_model(p.model_path);
  const std::filesystem::path cache_path =
      engine_cache_path(model_content_fingerprint(model, p.model_path));
  if (!p.force_engine_update) {
    std::error_code exists_error;
    const bool cached = std::filesystem::exists(cache_path, exists_error);
    std::vector<char> serialized;
    std::string reason;
    if (exists_error) {
      HOLOSCAN_LOG_WARN("Rebuilding the TensorRT engine: cannot inspect cached engine {}: {}",
                        cache_path.string(), exists_error.message());
    } else if (cached && !read_binary(cache_path, serialized, &reason)) {
      HOLOSCAN_LOG_WARN("Rebuilding the TensorRT engine: cannot read cached engine {}: {}",
                        cache_path.string(), reason);
    } else if (cached) {
      runtime_ = nvinfer1::createInferRuntime(*logger_);
      if (runtime_ != nullptr) {
        engine_ = runtime_->deserializeCudaEngine(serialized.data(), serialized.size());
      }
      if (engine_ == nullptr) {
        HOLOSCAN_LOG_WARN("Rebuilding the TensorRT engine: cannot deserialize cached engine {}",
                          cache_path.string());
      } else {
        try {
          validate_engine(*engine_);
          HOLOSCAN_LOG_INFO("Loaded TensorRT engine {}", cache_path.string());
          return;
        } catch (const std::exception& error) {
          HOLOSCAN_LOG_WARN("Rebuilding incompatible cached engine {}: {}", cache_path.string(),
                            error.what());
        }
      }
    }
  }
  destroy_trt(engine_);
  destroy_trt(runtime_);
  HOLOSCAN_LOG_INFO("Building TensorRT engine from {} (this may take several minutes)",
                    p.model_path);

  std::unique_ptr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(*logger_)};
  if (!builder) {
    throw std::runtime_error("failed to create TensorRT builder");
  }
#if NV_TENSORRT_MAJOR >= 10
  constexpr std::uint32_t kNetworkFlags = 0U;
#else
  constexpr std::uint32_t kNetworkFlags =
      1U << static_cast<std::uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
#endif
  std::unique_ptr<nvinfer1::INetworkDefinition> network{builder->createNetworkV2(kNetworkFlags)};
  std::unique_ptr<nvinfer1::IBuilderConfig> config{builder->createBuilderConfig()};
  if (!network || !config) {
    throw std::runtime_error("failed to create TensorRT network/configuration");
  }
  std::unique_ptr<nvonnxparser::IParser> parser{nvonnxparser::createParser(*network, *logger_)};
  if (!parser) {
    throw std::runtime_error("failed to create the TensorRT ONNX parser");
  }
  // model_path lets the parser resolve external weight files next to the model, as
  // parseFromFile() would.
  if (!parser->parse(model.data(), model.size(), p.model_path.c_str())) {
    std::string detail;
    for (std::int32_t index = 0; index < parser->getNbErrors(); ++index) {
      if (const auto* error = parser->getError(index); error != nullptr) {
        detail += (detail.empty() ? ": " : "; ") + std::string(error->desc());
      }
    }
    throw std::runtime_error("failed to parse LSTM ONNX model " + p.model_path + detail);
  }
  if (network->getNbInputs() != 3 || network->getNbOutputs() != 5) {
    throw std::runtime_error("LSTM model must have exactly three inputs and five outputs");
  }
  config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, p.max_workspace_size);
#if NV_TENSORRT_MAJOR < 11
  if (p.enable_fp16) {
    // Keep the supported TensorRT 10 flag despite its deprecation, as HoloInfer does.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    config->setFlag(nvinfer1::BuilderFlag::kFP16);
#pragma GCC diagnostic pop
  }
#endif

  // TensorRT's builder owns profiles. Supply the actual supported dimensions,
  // including dynamic spatial axes, rather than replacing every wildcard by 1.
  nvinfer1::IOptimizationProfile* profile = nullptr;
  for (int index = 0; index < network->getNbInputs(); ++index) {
    const nvinfer1::ITensor* input = network->getInput(index);
    const std::string_view name{input->getName()};
    const bool video = name == kInputVideo;
    if (!video && name != kInputCell && name != kInputHidden) {
      throw std::runtime_error("unexpected LSTM input binding: " + std::string(name));
    }
    const nvinfer1::Dims4 expected = dims4(video ? kVideoShape : kStateShape);
    const auto dims = input->getDimensions();
    if (dims.nbDims != expected.nbDims) {
      throw std::runtime_error("unexpected LSTM input rank: " + std::string(name));
    }
    bool dynamic = false;
    for (int axis = 0; axis < dims.nbDims; ++axis) {
      dynamic |= dims.d[axis] == -1;
      if (dims.d[axis] != -1 && dims.d[axis] != expected.d[axis]) {
        throw std::runtime_error("unexpected LSTM input dimensions: " + std::string(name));
      }
    }
    if (!dynamic) {
      continue;
    }
    if (profile == nullptr) {
      profile = builder->createOptimizationProfile();
    }
    if (profile == nullptr ||
        !profile->setDimensions(input->getName(), nvinfer1::OptProfileSelector::kMIN, expected) ||
        !profile->setDimensions(input->getName(), nvinfer1::OptProfileSelector::kOPT, expected) ||
        !profile->setDimensions(input->getName(), nvinfer1::OptProfileSelector::kMAX, expected)) {
      throw std::runtime_error("failed to configure LSTM optimization profile");
    }
  }
  if (profile != nullptr && config->addOptimizationProfile(profile) < 0) {
    throw std::runtime_error("failed to add LSTM optimization profile");
  }

  std::unique_ptr<nvinfer1::IHostMemory> plan{builder->buildSerializedNetwork(*network, *config)};
  if (!plan || plan->data() == nullptr || plan->size() == 0U) {
    throw std::runtime_error("failed to build TensorRT engine");
  }
  runtime_ = nvinfer1::createInferRuntime(*logger_);
  engine_ =
      runtime_ != nullptr ? runtime_->deserializeCudaEngine(plan->data(), plan->size()) : nullptr;
  if (engine_ == nullptr) {
    throw std::runtime_error("failed to deserialize newly built TensorRT engine");
  }
  validate_engine(*engine_);
  // The engine is usable; a cache that cannot be written only costs a rebuild on the next run.
  try {
    write_binary(cache_path, plan->data(), plan->size());
    HOLOSCAN_LOG_INFO("Saved TensorRT engine {}", cache_path.string());
  } catch (const std::exception& error) {
    HOLOSCAN_LOG_WARN("Using the built TensorRT engine without caching it: {}", error.what());
  }
}

// Device: the SDK selects the operator's CUDA device around compute() only
// (ScopedComputeCudaDevice in src/runtime/run_session_activation.cpp); lifecycle callbacks such as
// start() run on the calling thread's current device and SDK 5.1 has no public API to select the
// operator's device there. The engine, the execution context and the recurrent state buffers are
// therefore created on the current device, which assumes a single-GPU process (device 0, as on
// Jetson Thor and IGX), where it is the device compute() runs on.
void LstmInferenceOp::start() try {
  const SignalDispositionGuard signal_dispositions;
  release();
  load_or_build_engine();
  execution_context_ = engine_->createExecutionContext();
  if (execution_context_ == nullptr) {
    throw holoscan::RuntimeError{holoscan::ErrorCode::kFailure,
                                 "failed to create TensorRT execution context"};
  }
  for (std::size_t index = 0; index < 2U; ++index) {
    if (cudaError_t error = cudaMalloc(&cell_state_[index], kStateBytes); error != cudaSuccess) {
      throw holoscan::RuntimeError{cuda_error(error, "allocate LSTM cell state")};
    }
    if (cudaError_t error = cudaMalloc(&hidden_state_[index], kStateBytes); error != cudaSuccess) {
      throw holoscan::RuntimeError{cuda_error(error, "allocate LSTM hidden state")};
    }
  }
  current_state_ = 0U;
  state_initialized_ = false;
} catch (...) {
  release();  // whatever was created before the failure
  throw;
}

void LstmInferenceOp::release() noexcept {
  state_initialized_ = false;
  for (void*& state : cell_state_) {
    if (state != nullptr) {
      (void)cudaFree(state);
      state = nullptr;
    }
  }
  for (void*& state : hidden_state_) {
    if (state != nullptr) {
      (void)cudaFree(state);
      state = nullptr;
    }
  }
  destroy_trt(execution_context_);
  destroy_trt(engine_);
  destroy_trt(runtime_);
}

void LstmInferenceOp::stop() { release(); }

holoscan::expected<void, holoscan::Error> LstmInferenceOp::compute(
    holoscan::ExecutionContext& context) {
  // The owning sample carries the metadata whose capture time the outputs forward.
  auto sample = source_video.receive();
  if (!sample) {
    return holoscan::make_unexpected(std::move(sample).error());
  }
  const holoscan::Tensor& video = sample->data;
  const auto shape = video.shape_span();
  if (!std::equal(shape.begin(), shape.end(), kVideoShape.begin(), kVideoShape.end()) ||
      !video.is_contiguous() || video.data_as<float>() == nullptr) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kInvalidArgument,
                        "LstmInferenceOp expects CUDA float32 [1,480,854,3]"});
  }

  // Each step keeps the SDK's own error code and message.
  auto probs_loan =
      probs.allocate_tensor(holoscan::TensorLoanRequest{.shape = kProbsShape, .dtype = kFloat32});
  if (!probs_loan) {
    return holoscan::make_unexpected(std::move(probs_loan).error());
  }
  auto coords_loan = scaled_coords.allocate_tensor(
      holoscan::TensorLoanRequest{.shape = kCoordsShape, .dtype = kFloat32});
  if (!coords_loan) {
    return holoscan::make_unexpected(std::move(coords_loan).error());
  }
  auto masks_loan = binary_masks.allocate_tensor(
      holoscan::TensorLoanRequest{.shape = kMasksShape, .dtype = kFloat32});
  if (!masks_loan) {
    return holoscan::make_unexpected(std::move(masks_loan).error());
  }
  // A return between write() and commit() drops the writers and loans uncommitted. The SDK
  // abandons each such write itself, recording a kGuardDroppedWithoutCommit diagnostic for its
  // output and retiring the buffer (abandon_write() in src/runtime/runtime_tensor_output_pool.cpp
  // of Holoscan SDK 5.1), and the failed activation ends the run, so nothing more is done here.
  auto probs_writer = probs_loan->write(context.cuda_stream());
  if (!probs_writer) {
    return holoscan::make_unexpected(std::move(probs_writer).error());
  }
  auto coords_writer = coords_loan->write(context.cuda_stream());
  if (!coords_writer) {
    return holoscan::make_unexpected(std::move(coords_writer).error());
  }
  auto masks_writer = masks_loan->write(context.cuda_stream());
  if (!masks_writer) {
    return holoscan::make_unexpected(std::move(masks_writer).error());
  }

  if (!state_initialized_) {
    // Initialize only the first input state on the same stream as inference.
    // Subsequent activations reuse this partition's ordered runtime stream.
    for (void* state : {cell_state_[current_state_], hidden_state_[current_state_]}) {
      if (const auto error = cudaMemsetAsync(state, 0, kStateBytes, context.cuda_stream().get());
          error != cudaSuccess) {
        return holoscan::make_unexpected(cuda_error(error, "initialize recurrent state"));
      }
    }
    state_initialized_ = true;
  }
  const std::uint32_t next_state = 1U - current_state_;
  const nvinfer1::Dims4 video_dims = dims4(kVideoShape);
  const nvinfer1::Dims4 state_dims = dims4(kStateShape);
  if (!execution_context_->setInputShape(kInputVideo.data(), video_dims) ||
      !execution_context_->setInputShape(kInputCell.data(), state_dims) ||
      !execution_context_->setInputShape(kInputHidden.data(), state_dims) ||
      !execution_context_->setTensorAddress(kInputVideo.data(), const_cast<void*>(video.data())) ||
      !execution_context_->setTensorAddress(kInputCell.data(), cell_state_[current_state_]) ||
      !execution_context_->setTensorAddress(kInputHidden.data(), hidden_state_[current_state_]) ||
      !execution_context_->setTensorAddress(kOutputCell.data(), cell_state_[next_state]) ||
      !execution_context_->setTensorAddress(kOutputHidden.data(), hidden_state_[next_state]) ||
      !execution_context_->setTensorAddress(kOutputProbs.data(), probs_writer->data()) ||
      !execution_context_->setTensorAddress(kOutputCoords.data(), coords_writer->data()) ||
      !execution_context_->setTensorAddress(kOutputMasks.data(), masks_writer->data())) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kFailure, "failed to bind LSTM TensorRT tensors"});
  }
  if (!execution_context_->enqueueV3(context.cuda_stream().get())) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kFailure, "TensorRT LSTM enqueue failed"});
  }

  auto probs_committed = std::move(*probs_writer).commit();
  if (!probs_committed) {
    return holoscan::make_unexpected(std::move(probs_committed).error());
  }
  auto coords_committed = std::move(*coords_writer).commit();
  if (!coords_committed) {
    return holoscan::make_unexpected(std::move(coords_committed).error());
  }
  auto masks_committed = std::move(*masks_writer).commit();
  if (!masks_committed) {
    return holoscan::make_unexpected(std::move(masks_committed).error());
  }
  // All three outputs carry the source frame's capture time. The SDK never substitutes a time
  // for an absent one, and neither does this operator: without a valid capture time the outputs
  // are emitted without one.
  holoscan::EmitOptions emit{};
  if (const holoscan::TimePoint capture = sample->metadata.capture_time(); capture.valid()) {
    emit.capture_time = capture;
  }
  // The three emits are not atomic: a failure after the first leaves the frame partly published.
  // A failed compute() ends the run, so no other frame ever follows a partly published one.
  if (auto result = probs.emit(std::move(*probs_loan), emit); !result) {
    return result;
  }
  if (auto result = scaled_coords.emit(std::move(*coords_loan), emit); !result) {
    return result;
  }
  if (auto result = binary_masks.emit(std::move(*masks_loan), emit); !result) {
    return result;
  }
  // The new recurrent state becomes current only once the frame is fully published.
  current_state_ = next_state;
  return {};
}

}  // namespace context_aware_encoding
