// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Builds small TensorRT engines with the LSTM model's tensor names and checks validate_engine():
// an engine with exactly the expected bindings is accepted, and each fixture that breaks one
// property is rejected with the message for that property, before any inference could use it.
//
// Branches covered: the I/O tensor count; a binding's direction, data type or name (one check,
// exercised by a renamed tensor and by an INT32 tensor); a binding's rank; a static shape that
// differs from the model's. Not covered: tensor location and format (FP32 network I/O is always
// linear device memory unless I/O formats are restricted, which TensorRT permits for FP32 only
// in platform-dependent ways), setInputShape() rejecting the expected input shape and the output
// shapes resolved from it (both need dynamic dimensions with an optimization profile; every
// static fixture is fully checked before them), and a failure to create the validation context
// (it needs exhausted device memory).

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Exercise the private engine validator without exposing a test-only public API.
#include "use_cases/endoscopy/inference/lstm_inference_v5.cpp"  // NOLINT(build/include)

namespace {

class TestLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) {
      std::cerr << message << '\n';
    }
  }
};

/// Which property of the model's bindings a fixture breaks.
enum class Fixture {
  kValid,           // every binding as the model has it
  kOversizedProbs,  // probs:0 is [1, 480*854*3]: it would overflow the 7-float output loan
  kMissingOutput,   // no Localize/scaled_coords:0: seven I/O tensors
  kRenamedOutput,   // the masks are named binary_masks:0
  kIntegerOutput,   // Localize/scaled_coords:0 is INT32
  kWrongRank,       // Localize/scaled_coords:0 is [1, 14]
};

struct Case {
  Fixture fixture;
  const char* name;
  const char* expected_error;  // nullptr: validate_engine() must accept the engine
};

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

/// A serialized engine with the LSTM model's eight bindings, one of them broken by fixture.
std::unique_ptr<nvinfer1::IHostMemory> build(nvinfer1::IBuilder& builder, Fixture fixture) {
  std::unique_ptr<nvinfer1::INetworkDefinition> network{builder.createNetworkV2(0U)};
  std::unique_ptr<nvinfer1::IBuilderConfig> configuration{builder.createBuilderConfig()};
  require(network && configuration, "TensorRT network/configuration unavailable");
  auto mark = [&](nvinfer1::ITensor* tensor, const char* name) {
    require(tensor != nullptr, std::string("failed to create fixture output ") + name);
    tensor->setName(name);
    network->markOutput(*tensor);
  };

  // probs:0 from the video input: seven of its values, or (oversized) all of them.
  auto* video =
      network->addInput("data_ph:0", nvinfer1::DataType::kFLOAT, nvinfer1::Dims4{1, 480, 854, 3});
  require(video != nullptr, "failed to create the video input");
  nvinfer1::ITensor* probs = video;
  if (fixture != Fixture::kOversizedProbs) {
    auto* slice = network->addSlice(*video, nvinfer1::Dims4{0, 0, 0, 0},
                                    nvinfer1::Dims4{1, 1, 7, 1}, nvinfer1::Dims4{1, 1, 1, 1});
    require(slice != nullptr, "failed to create the probability slice");
    probs = slice->getOutput(0);
  }
  auto* flattened = network->addShuffle(*probs);
  require(flattened != nullptr, "failed to create the probability reshape");
  flattened->setReshapeDimensions(fixture == Fixture::kOversizedProbs
                                      ? nvinfer1::Dims2{1, 480 * 854 * 3}
                                      : nvinfer1::Dims2{1, 7});
  mark(flattened->getOutput(0), "probs:0");

  // The recurrent states pass through.
  for (const auto& [input, output] : {std::pair{"cellstate_ph:0", "Model/net_states:0"},
                                      std::pair{"hiddenstate_ph:0", "Model/net_hidden:0"}}) {
    auto* state =
        network->addInput(input, nvinfer1::DataType::kFLOAT, nvinfer1::Dims4{1, 60, 107, 7});
    require(state != nullptr, std::string("failed to create input ") + input);
    auto* identity = network->addIdentity(*state);
    mark(identity != nullptr ? identity->getOutput(0) : nullptr, output);
  }

  // The coordinates and masks are constants.
  static const std::vector<float> coordinates(14U, 0.0F);
  static const std::vector<std::int32_t> integer_coordinates(14U, 0);
  static const std::vector<float> masks(7U * 60U * 107U, 0.0F);
  if (fixture != Fixture::kMissingOutput) {
    const nvinfer1::Weights weights =
        fixture == Fixture::kIntegerOutput
            ? nvinfer1::Weights{nvinfer1::DataType::kINT32, integer_coordinates.data(),
                                static_cast<std::int64_t>(integer_coordinates.size())}
            : nvinfer1::Weights{nvinfer1::DataType::kFLOAT, coordinates.data(),
                                static_cast<std::int64_t>(coordinates.size())};
    const nvinfer1::Dims dimensions = fixture == Fixture::kWrongRank
                                          ? nvinfer1::Dims{nvinfer1::Dims2{1, 14}}
                                          : nvinfer1::Dims{nvinfer1::Dims3{1, 7, 2}};
    auto* constant = network->addConstant(dimensions, weights);
    mark(constant != nullptr ? constant->getOutput(0) : nullptr, "Localize/scaled_coords:0");
  }
  auto* mask_constant = network->addConstant(
      nvinfer1::Dims4{1, 7, 60, 107}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, masks.data(),
                                                        static_cast<std::int64_t>(masks.size())});
  mark(mask_constant != nullptr ? mask_constant->getOutput(0) : nullptr,
       fixture == Fixture::kRenamedOutput ? "binary_masks:0" : "Localize_1/binary_masks:0");

  std::unique_ptr<nvinfer1::IHostMemory> serialized{
      builder.buildSerializedNetwork(*network, *configuration)};
  require(serialized != nullptr, "failed to build the engine fixture");
  return serialized;
}

void check(nvinfer1::IBuilder& builder, nvinfer1::IRuntime& runtime, const Case& test) {
  const std::string name = test.name;
  const auto serialized = build(builder, test.fixture);
  std::unique_ptr<nvinfer1::ICudaEngine> engine{
      runtime.deserializeCudaEngine(serialized->data(), serialized->size())};
  require(engine != nullptr, name + ": failed to deserialize the engine fixture");
  try {
    context_aware_encoding::validate_engine(*engine);
  } catch (const std::runtime_error& error) {
    require(test.expected_error != nullptr,
            name + ": a valid engine was rejected: " + std::string(error.what()));
    require(std::string_view(error.what()) == test.expected_error,
            name + ": rejected with \"" + error.what() + "\", expected \"" + test.expected_error +
                "\"");
    std::cout << "rejected " << name << ": " << error.what() << '\n';
    return;
  }
  if (test.expected_error != nullptr) {
    throw std::runtime_error(name + ": accepted, expected rejection \"" + test.expected_error +
                             "\"");
  }
  std::cout << "accepted " << name << '\n';
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cout << "no CUDA device; skipped\n";
    return 77;  // CTest SKIP_RETURN_CODE
  }
  try {
    TestLogger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(logger)};
    require(builder != nullptr, "TensorRT builder unavailable");
    std::unique_ptr<nvinfer1::IRuntime> runtime{nvinfer1::createInferRuntime(logger)};
    require(runtime != nullptr, "TensorRT runtime unavailable");
    const Case cases[] = {
        {Fixture::kValid, "valid engine", nullptr},
        {Fixture::kOversizedProbs, "oversized probabilities",
         "incompatible TensorRT LSTM shape: probs:0"},
        {Fixture::kMissingOutput, "missing coordinates output",
         "LSTM engine must have exactly three inputs and five outputs"},
        {Fixture::kRenamedOutput, "renamed masks output",
         "incompatible TensorRT LSTM binding: Localize_1/binary_masks:0"},
        {Fixture::kIntegerOutput, "INT32 coordinates output",
         "incompatible TensorRT LSTM binding: Localize/scaled_coords:0"},
        {Fixture::kWrongRank, "rank-2 coordinates output",
         "incompatible TensorRT LSTM rank: Localize/scaled_coords:0"},
    };
    for (const Case& test : cases) check(*builder, *runtime, test);
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "validate_engine accepted the valid engine and rejected every malformed one\n";
  return 0;
}
