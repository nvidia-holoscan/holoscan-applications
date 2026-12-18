// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Endoscopy use case: the tool-tracking ConvLSTM finds surgical tools, and InferenceToPolicyOp
// turns its class probabilities and masks into one policy map per frame.
//
//   RGB -> VideoPreprocessorOp -> LstmInferenceOp -> InferenceToPolicyOp -> policy map

#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/graph.hpp>

#include "policy/inference_to_policy/inference_to_policy.hpp"
#include "policy/inference_to_policy/inference_to_policy_config.hpp"
#include "use_cases/endoscopy/inference/lstm_inference_v5.hpp"
#include "use_cases/endoscopy/inference/tool_coordinates_sink.hpp"
#include "use_cases/endoscopy/inference/video_preprocessor.hpp"
#include "use_cases/use_case.hpp"

namespace context_aware_encoding {
namespace {

// Operator names in the graph, which also bind their outputs to the device.
constexpr std::string_view kPreprocessorOperator = "video_preprocessor";
constexpr std::string_view kInferenceOperator = "lstm_inference";
constexpr std::string_view kPolicyOperator = "inference_to_policy";
constexpr std::string_view kCoordinatesOperator = "tool_coordinates_sink";

class EndoscopyUseCase final : public UseCase {
 public:
  [[nodiscard]] std::string_view name() const override { return "endoscopy"; }

  [[nodiscard]] std::string_view usage() const override {
    return "  endoscopy:\n"
           "  --model FILE               Override tool_loc_convlstm.onnx in the data directory\n"
           "  --engine-cache DIR         TensorRT cache (default: DATA/engines)\n";
  }

  // An explicitly empty value is an error rather than a request for the default, so a script
  // whose variable expanded to nothing does not silently run another model or cache.
  bool parse_option(std::string_view option, std::string_view value) override {
    if (option == "--model") {
      if (value.empty()) throw std::invalid_argument("--model requires a path");
      model_ = value;
    } else if (option == "--engine-cache") {
      if (value.empty()) throw std::invalid_argument("--engine-cache requires a path");
      engine_cache_ = value;
    } else {
      return false;
    }
    return true;
  }

  void validate(const UseCaseSettings& settings) override {
    const std::filesystem::path data(settings.source.directory);
    if (model_.empty()) model_ = (data / "tool_loc_convlstm.onnx").string();
    if (engine_cache_.empty()) engine_cache_ = (data / "engines").string();
    std::error_code error;
    const bool model_found = std::filesystem::is_regular_file(model_, error);
    if (error && error != std::errc::no_such_file_or_directory) {
      throw std::invalid_argument("cannot check the model " + model_ + ": " + error.message());
    }
    if (!model_found) {
      throw std::invalid_argument("model is missing: " + model_ +
                                  "; run use_cases/endoscopy/prepare_data.py first");
    }
    // The model's input size (video_preprocessor.hpp) is the only frame size this use case accepts.
    if (settings.source.width != kModelInputWidth || settings.source.height != kModelInputHeight) {
      throw std::invalid_argument("the endoscopy use case requires " +
                                  std::to_string(kModelInputWidth) + "x" +
                                  std::to_string(kModelInputHeight) + " RGB input");
    }
    if (!settings.policy_config.empty()) {
      config_ = load_cae_policy_config(settings.policy_config);
    }
  }

  [[nodiscard]] PolicyBranch build(holoscan::Graph& graph,
                                   const holoscan::Output<holoscan::schema::ImageT>& rgb,
                                   const UseCaseSettings& settings) override {
    const holoscan::ConnectionOptions lossless{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                               .queue_depth = 2U};
    auto preprocessor = graph.op<VideoPreprocessorOp>(kPreprocessorOperator);
    preprocessor.set_params(
        VideoPreprocessorParams{.width = settings.source.width, .height = settings.source.height});
    auto inference = graph.op<LstmInferenceOp>(kInferenceOperator);
    inference.set_params(
        LstmInferenceParams{.model_path = model_, .engine_cache_dir = engine_cache_});
    auto policy = graph.op<InferenceToPolicyOp>(kPolicyOperator);
    policy.set_params(make_inference_to_policy_params(config_));

    graph.add_flow(rgb, preprocessor->input, lossless);
    graph.add_flow(preprocessor->output, inference->source_video, lossless);
    // Only the class probabilities and masks drive the policy; the tool coordinates are consumed
    // and dropped.
    auto coordinates = graph.op<ToolCoordinatesSinkOp>(kCoordinatesOperator);
    graph.add_flow(inference->probs, policy->probs, lossless);
    graph.add_flow(inference->binary_masks, policy->binary_masks, lossless);
    graph.add_flow(inference->scaled_coords, coordinates->scaled_coords, lossless);

    return PolicyBranch{
        .policy = &policy->policy,
        .description =
            PolicyMapDescription{
                .width = static_cast<std::uint32_t>(kPolicyWidth),
                .height = static_cast<std::uint32_t>(kPolicyHeight),
                .cells = "the tool-tracking model's mask cells, about 8x8 pixels",
                .config_json = config_json(config_),
            },
        .device_outputs = {{std::string(kPreprocessorOperator), "source_video"},
                           {std::string(kInferenceOperator), "probs"},
                           {std::string(kInferenceOperator), "scaled_coords"},
                           {std::string(kInferenceOperator), "binary_masks"},
                           {std::string(kPolicyOperator), "policy"}},
        .summary = describe(config_),
    };
  }

 private:
  std::string model_;         // empty until validate(): DATA/tool_loc_convlstm.onnx
  std::string engine_cache_;  // empty until validate(): DATA/engines
  CaePolicyConfig config_;    // built-in defaults, the same as use_cases/endoscopy/config.json
};

}  // namespace

std::unique_ptr<UseCase> make_endoscopy_use_case() { return std::make_unique<EndoscopyUseCase>(); }

}  // namespace context_aware_encoding
