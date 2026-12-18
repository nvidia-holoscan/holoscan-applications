// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Synthetic use case: model-free policy maps for data-free runs and CI.
//
//   RGB -> SyntheticPolicyOp -> policy map

#include <memory>
#include <sstream>
#include <string>
#include <string_view>

#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/graph.hpp>

#include "use_cases/synthetic/synthetic_policy.hpp"
#include "use_cases/use_case.hpp"

namespace context_aware_encoding {
namespace {

// Name of the SyntheticPolicyOp in the graph, which also binds its output to the device.
constexpr std::string_view kPolicyOperator = "synthetic_policy";

class SyntheticUseCase final : public UseCase {
 public:
  [[nodiscard]] std::string_view name() const override { return "synthetic"; }
  [[nodiscard]] std::string_view usage() const override { return {}; }
  bool parse_option(std::string_view /*option*/, std::string_view /*value*/) override {
    return false;
  }

  void validate(const UseCaseSettings& settings) override {
    if (!settings.policy_config.empty()) {
      config_ = load_synthetic_policy_config(settings.policy_config);
    }
  }

  [[nodiscard]] PolicyBranch build(holoscan::Graph& graph,
                                   const holoscan::Output<holoscan::schema::ImageT>& rgb,
                                   const UseCaseSettings& /*settings*/) override {
    auto policy = graph.op<SyntheticPolicyOp>(kPolicyOperator, config_);
    graph.add_flow(rgb, policy->frame,
                   holoscan::ConnectionOptions{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                               .queue_depth = 2U});
    std::ostringstream config;
    config << "{\"grid_width\": " << config_.grid_width
           << ", \"grid_height\": " << config_.grid_height
           << ", \"band_width\": " << config_.band_width << '}';
    std::ostringstream summary;
    summary << "grid=" << config_.grid_width << 'x' << config_.grid_height
            << " band_width=" << config_.band_width;
    return PolicyBranch{
        .policy = &policy->policy,
        .description =
            PolicyMapDescription{
                .width = config_.grid_width,
                .height = config_.grid_height,
                .cells = "synthetic cells of equal size",
                .config_json = config.str(),
            },
        .device_outputs = {{std::string(kPolicyOperator), "policy"}},
        .summary = summary.str(),
    };
  }

 private:
  SyntheticPolicyConfig config_;  // built-in defaults, the same as use_cases/synthetic/config.json
};

}  // namespace

std::unique_ptr<UseCase> make_synthetic_use_case() { return std::make_unique<SyntheticUseCase>(); }

}  // namespace context_aware_encoding
