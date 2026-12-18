// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Runs InferenceToPolicyOp in a compiled graph between a synthetic model-output source and a
// capture sink, once per scenario.
//
// The valid scenario checks the published payload contract (MONO8 107x60 device map, frame_id,
// header capture time with no device_sequence), per-frame values, device-side poisoning, lossless
// one-in/one-out order and that the run ends on the sink's completion request without an error.
//
// The error scenarios each break one input property and expect the operator's exact failure:
//   - masks one frame late: the masks output skips its first publication, so the aligned pair
//     joins probabilities and masks of different publication sequences;
//   - a skipped frame: frame 3's two outputs carry different capture times, so the aligned
//     trigger retires both without an activation and frame 4 follows frame 2;
//   - masks of shape [1, 7, 60, 106] instead of [1, 7, 60, 107];
//   - outputs without a capture time. The operator also rejects these itself, but its trigger,
//     OnAligned, aligns on capture time and the SDK rejects a capture-less sample when it reaches
//     the aligned join, before compute(); the scenario therefore accepts either rejection, as long
//     as it is attributed to the operator and the run fails without emitting a map.
// Every run ends by itself, by the completion request or the failure, so no check depends on
// timing.

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <holoscan/time/time_point.hpp>

#include "policy/inference_to_policy/inference_to_policy.hpp"

namespace endo = context_aware_encoding;

namespace {

constexpr std::uint32_t kFrames = 6U;
constexpr std::uint32_t kPoisonFrame = 4U;  // 1-based
constexpr DLDataType kFloat{kDLFloat, 32U, 1U};
constexpr const char* kPolicyName = "inference_to_policy";
// Longest wait for a run that should end by itself; reaching it is a failure.
constexpr auto kRunDeadline = std::chrono::seconds{60};

enum class Scenario {
  kValid,          // kFrames well-formed frames
  kMasksLate,      // the masks output starts one publication late
  kSkippedFrame,   // frame 3 is retired by the aligned trigger, so frame 4 follows frame 2
  kMaskLayout,     // masks [1, 7, 60, 106]
  kNoCaptureTime,  // outputs without a capture time
};

struct Captured {
  std::uint64_t frame_id{};
  std::int64_t capture_ns{};
  bool has_header{};
  std::uint64_t header_device_sequence{};
  std::int64_t header_capture_ns{};
  std::int32_t width{};
  std::int32_t height{};
  bool mono8{};
  std::array<std::uint8_t, endo::kPolicyCells> values{};
};

/// Shared by the operators of one run; the test reads it after the run has ended.
struct Observation {
  std::vector<Captured> frames;
  std::vector<std::int64_t> source_capture_ns;  // per activation that emitted, in order
};

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

// Frame n (1-based) covers row n with grasper (Protect) at probability 0.9; frame kPoisonFrame
// carries a NaN probability.
void fill_frame(std::uint32_t frame, std::array<float, endo::kToolClasses>& probs,
                std::vector<float>& masks) {
  probs.fill(0.0F);
  std::fill(masks.begin(), masks.end(), 0.0F);
  probs[0] = frame == kPoisonFrame ? std::numeric_limits<float>::quiet_NaN() : 0.9F;
  for (std::size_t column = 0; column < endo::kPolicyWidth; ++column) {
    masks[(frame * endo::kPolicyWidth) + column] = 1.0F;  // class 0, row = frame
  }
}

[[nodiscard]] std::uint32_t activations(Scenario scenario) {
  switch (scenario) {
    case Scenario::kValid:
      return kFrames;
    case Scenario::kMasksLate:
      return 3U;
    case Scenario::kSkippedFrame:
      return 4U;
    case Scenario::kMaskLayout:
    case Scenario::kNoCaptureTime:
      return 1U;
  }
  return 0U;
}

class FakeInferenceOp final : public holoscan::Operator<> {
 public:
  FakeInferenceOp(Scenario scenario, std::shared_ptr<Observation> observation)
      : scenario_(scenario), observation_(std::move(observation)) {}

  void setup(holoscan::OperatorSpec& spec) override {
    const auto device_float = [](std::uint32_t rank) {
      return holoscan::TensorRepresentation{
          .memory_kind = holoscan::MemoryKind::kCudaDevice,
          .dtype = kFloat,
          .rank = rank,
          .strides = holoscan::TensorStridePolicy::kContiguousOnly};
    };
    spec.output(probs, "probs")
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = device_float(2U),
            .bounds = holoscan::tensor_bounds(endo::kToolClasses * sizeof(float)),
            .storage = holoscan::TensorOutputStorage::kRuntimePool});
    spec.output(binary_masks, "binary_masks")
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = device_float(4U),
            .bounds =
                holoscan::tensor_bounds(endo::kToolClasses * endo::kPolicyCells * sizeof(float)),
            .storage = holoscan::TensorOutputStorage::kRuntimePool});
  }
  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = std::chrono::milliseconds{2}});
    return result;
  }
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    if (activation_ >= activations(scenario_)) return {};
    const std::uint32_t frame = ++activation_;
    fill_frame(frame, host_probs_, host_masks_);
    const auto stream = context.cuda_stream();

    // What this activation emits, per scenario.
    const bool emit_masks = !(scenario_ == Scenario::kMasksLate && frame == 1U);
    const std::size_t mask_width =
        scenario_ == Scenario::kMaskLayout ? endo::kPolicyWidth - 1U : endo::kPolicyWidth;
    std::optional<holoscan::TimePoint> capture = context.activation_time();
    std::optional<holoscan::TimePoint> masks_capture = capture;
    if (scenario_ == Scenario::kNoCaptureTime) {
      capture.reset();
      masks_capture.reset();
    } else if (scenario_ == Scenario::kSkippedFrame && frame == 3U) {
      // 1 us apart: never aligned with a zero window; both stay before the next activation.
      masks_capture->timestamp_ns += 1000;
    }

    const std::array<std::int64_t, 2> probs_shape{1, endo::kToolClasses};
    const std::array<std::int64_t, 4> masks_shape{1, endo::kToolClasses, endo::kPolicyHeight,
                                                  static_cast<std::int64_t>(mask_width)};
    auto probs_loan =
        probs.allocate_tensor(holoscan::TensorLoanRequest{.shape = probs_shape, .dtype = kFloat});
    if (!probs_loan) return holoscan::make_unexpected(std::move(probs_loan).error());
    auto probs_writer = probs_loan->write(stream);
    if (!probs_writer) return holoscan::make_unexpected(std::move(probs_writer).error());
    // Pageable host sources: the copies are staged before cudaMemcpyAsync returns.
    if (cudaMemcpyAsync(probs_writer->data(), host_probs_.data(), sizeof(host_probs_),
                        cudaMemcpyHostToDevice, stream.get()) != cudaSuccess) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kFailure});
    }
    if (auto ok = std::move(*probs_writer).commit(); !ok) {
      return ok;
    }
    if (auto ok =
            probs.emit(std::move(*probs_loan), holoscan::EmitOptions{.capture_time = capture});
        !ok) {
      return ok;
    }
    if (capture) observation_->source_capture_ns.push_back(capture->timestamp_ns);
    if (!emit_masks) return {};

    auto masks_loan = binary_masks.allocate_tensor(
        holoscan::TensorLoanRequest{.shape = masks_shape, .dtype = kFloat});
    if (!masks_loan) return holoscan::make_unexpected(std::move(masks_loan).error());
    auto masks_writer = masks_loan->write(stream);
    if (!masks_writer) return holoscan::make_unexpected(std::move(masks_writer).error());
    const std::size_t mask_elements = endo::kToolClasses * endo::kPolicyHeight * mask_width;
    if (cudaMemcpyAsync(masks_writer->data(), host_masks_.data(), mask_elements * sizeof(float),
                        cudaMemcpyHostToDevice, stream.get()) != cudaSuccess) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kFailure});
    }
    if (auto ok = std::move(*masks_writer).commit(); !ok) {
      return ok;
    }
    return binary_masks.emit(std::move(*masks_loan),
                             holoscan::EmitOptions{.capture_time = masks_capture});
  }

  holoscan::Output<holoscan::Tensor> probs;
  holoscan::Output<holoscan::Tensor> binary_masks;

 private:
  Scenario scenario_;
  std::shared_ptr<Observation> observation_;
  std::uint32_t activation_{};
  std::array<float, endo::kToolClasses> host_probs_{};
  std::vector<float> host_masks_ = std::vector<float>(endo::kToolClasses * endo::kPolicyCells);
};

class CaptureOp final : public holoscan::Operator<> {
 public:
  CaptureOp(std::uint32_t expected, std::shared_ptr<Observation> observation)
      : expected_(expected), observation_(std::move(observation)) {}

  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(policy, "policy").queue_depth(2U);
  }
  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{policy});
    return result;
  }
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    auto view = policy.selected_sample();
    if (!view) return holoscan::make_unexpected(std::move(view).error());
    const auto& sample = view->sample();
    Captured captured;
    captured.frame_id = sample.metadata.frame_id;
    captured.capture_ns = sample.metadata.capture_timestamp_ns;
    captured.has_header = static_cast<bool>(sample.data.header);
    if (captured.has_header) {
      captured.header_device_sequence = sample.data.header->device_sequence;
      captured.header_capture_ns = sample.data.header->capture_timestamp_ns;
    }
    captured.width = sample.data.width;
    captured.height = sample.data.height;
    captured.mono8 = sample.data.encoding == holoscan::schema::ImageEncoding_MONO8;
    if (!sample.data.data || sample.data.data->nbytes() != endo::kPolicyCells) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kInvalidArgument});
    }
    if (auto ok = sample.data.data->copy_to_host(captured.values.data(), captured.values.size(),
                                                 context.cuda_stream().get());
        !ok) {
      return holoscan::make_unexpected(ok.error());
    }
    observation_->frames.push_back(captured);
    if (observation_->frames.size() == expected_) context.request_completion();
    return {};
  }

  holoscan::Input<holoscan::schema::ImageT> policy;

 private:
  std::uint32_t expected_;
  std::shared_ptr<Observation> observation_;
};

/// The outcome of one run.
struct Outcome {
  holoscan::RunTermination termination{};
  std::vector<holoscan::Diagnostic> errors;  // error-severity diagnostics
  std::shared_ptr<Observation> observation;
};

Outcome run(Scenario scenario, const std::string& name) {
  auto observation = std::make_shared<Observation>();
  holoscan::Graph graph{"inference-to-policy-test"};
  auto source = graph.op<FakeInferenceOp>("fake_inference", scenario, observation);
  auto policy_op = graph.op<endo::InferenceToPolicyOp>(kPolicyName);
  endo::CaePolicyConfig config;
  config.class_policies[0] = 1U;  // grasper -> protect
  policy_op.set_params(endo::make_inference_to_policy_params(config));
  auto capture = graph.op<CaptureOp>("capture", kFrames, observation);
  const holoscan::ConnectionOptions lossless{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 2U};
  graph.add_flow(source->probs, policy_op->probs, lossless);
  graph.add_flow(source->binary_masks, policy_op->binary_masks, lossless);
  graph.add_flow(policy_op->policy, capture->policy, lossless);
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  holoscan::CompileOptions options;
  for (const auto& [op, port] :
       {std::pair{"fake_inference", "probs"}, std::pair{"fake_inference", "binary_masks"},
        std::pair{kPolicyName, "policy"}}) {
    options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
        .operator_path = op, .output_port = port, .device = holoscan::DeviceId{0}});
  }
  const auto plan = holoscan::compile(graph, std::move(options));
  if (!plan.ok()) {
    std::cerr << holoscan::format_diagnostics(plan.diagnostics(), plan.graph()) << '\n';
    throw std::runtime_error(name + ": the graph did not compile");
  }
  auto session = holoscan::run_async(plan);
  const bool ended = session.wait_for(kRunDeadline);
  if (!ended) session.request_stop();
  session.wait();
  const auto diagnostics = session.diagnostics();
  if (!diagnostics.empty()) {
    std::cerr << name << ": run diagnostics:\n"
              << holoscan::format_diagnostics(diagnostics, plan.graph()) << '\n';
  }
  require(ended, name + ": the run did not end by itself");
  Outcome outcome{.termination = session.termination(), .errors = {}, .observation = observation};
  for (const auto& diagnostic : diagnostics) {
    if (diagnostic.severity == holoscan::DiagnosticSeverity::kError) {
      outcome.errors.push_back(diagnostic);
    }
  }
  return outcome;
}

[[nodiscard]] bool is_policy_callback_failure(const holoscan::Diagnostic& diagnostic) {
  return diagnostic.token == "RUNTIME_OPERATOR_CALLBACK_FAILED" && diagnostic.detail &&
         diagnostic.detail->operator_path == kPolicyName &&
         diagnostic.detail->operation == holoscan::DiagnosticOperation::kCompute;
}

/// The run failed at InferenceToPolicyOp's compute() with exactly this message and code, after
/// emitting `maps` maps.
void require_operator_failure(const Outcome& outcome, const std::string& name,
                              const std::string& message, std::size_t maps) {
  require(outcome.termination == holoscan::RunTermination::kFailed, name + ": the run must fail");
  const auto failures = std::ranges::count_if(outcome.errors, is_policy_callback_failure);
  require(failures == 1, name +
                             ": expected exactly one failed InferenceToPolicyOp activation, got " +
                             std::to_string(failures));
  const auto& failure = *std::ranges::find_if(outcome.errors, is_policy_callback_failure);
  require(failure.detail->error.code == holoscan::ErrorCode::kInvalidArgument,
          name + ": the failure must be kInvalidArgument");
  require(
      failure.detail->error.message == message,
      name + ": failure \"" + failure.detail->error.message + "\", expected \"" + message + "\"");
  require(outcome.observation->frames.size() == maps,
          name + ": " + std::to_string(outcome.observation->frames.size()) +
              " maps emitted, expected " + std::to_string(maps));
}

void test_valid() {
  const Outcome outcome = run(Scenario::kValid, "valid");
  require(outcome.errors.empty(), "valid: the run reported an error diagnostic");
  require(outcome.termination == holoscan::RunTermination::kRequestedCompleted,
          "valid: the run must end by the sink's completion request");

  const Observation& observed = *outcome.observation;
  require(observed.frames.size() == kFrames, "one policy map per frame");
  for (std::uint32_t i = 0; i < kFrames; ++i) {
    const Captured& got = observed.frames[i];
    const std::uint32_t frame = i + 1U;
    require(got.frame_id == frame, "frame_id must be the 1-based frame number");
    require(got.has_header && got.header_device_sequence == 0U,
            "the header must not claim a device sequence");
    require(got.capture_ns == observed.source_capture_ns.at(i),
            "the policy sample must forward the source frame's capture time");
    require(got.header_capture_ns == got.capture_ns,
            "the header must carry the same capture time as the policy sample");
    require(i == 0U || got.capture_ns > observed.frames[i - 1U].capture_ns,
            "capture times must increase frame by frame");
    require(got.width == 107 && got.height == 60 && got.mono8, "payload must be MONO8 107x60");
    for (std::size_t row = 0; row < endo::kPolicyHeight; ++row) {
      for (std::size_t column = 0; column < endo::kPolicyWidth; ++column) {
        const std::uint8_t value = got.values[(row * endo::kPolicyWidth) + column];
        const std::uint8_t expected =
            frame == kPoisonFrame ? endo::kInvalidPolicyValue : (row == frame ? 1U : 3U);
        require(value == expected, "frame " + std::to_string(frame) + " row " +
                                       std::to_string(row) + " has value " + std::to_string(value) +
                                       ", expected " + std::to_string(expected));
      }
    }
  }
  std::cout << "passed: valid\n";
}

void test_masks_late() {
  // Probabilities 1 is retired as misaligned (its masks never come); probabilities 2 then pairs
  // with masks 1, which carry frame 2's capture time.
  require_operator_failure(run(Scenario::kMasksLate, "masks_late"), "masks_late",
                           "InferenceToPolicyOp: probabilities and masks belong to different "
                           "frames: probs sequence=2 masks sequence=1",
                           0U);
  std::cout << "passed: masks_late\n";
}

void test_skipped_frame() {
  const Outcome outcome = run(Scenario::kSkippedFrame, "skipped_frame");
  require_operator_failure(outcome, "skipped_frame",
                           "InferenceToPolicyOp: frame sequence is not contiguous: previous=2 "
                           "current=4",
                           2U);
  for (std::uint32_t i = 0; i < 2U; ++i) {
    require(outcome.observation->frames[i].frame_id == i + 1U,
            "skipped_frame: frames 1 and 2 must be emitted in order");
  }
  std::cout << "passed: skipped_frame\n";
}

void test_mask_layout() {
  constexpr std::size_t kMaskBytes =
      endo::kToolClasses * endo::kPolicyHeight * (endo::kPolicyWidth - 1U) * sizeof(float);
  require_operator_failure(run(Scenario::kMaskLayout, "mask_layout"), "mask_layout",
                           "InferenceToPolicyOp: unexpected model output layout at frame 1: "
                           "probs bytes=" +
                               std::to_string(endo::kToolClasses * sizeof(float)) +
                               " masks bytes=" + std::to_string(kMaskBytes),
                           0U);
  std::cout << "passed: mask_layout\n";
}

void test_no_capture_time() {
  const std::string name = "no_capture_time";
  const Outcome outcome = run(Scenario::kNoCaptureTime, name);
  require(outcome.termination == holoscan::RunTermination::kFailed, name + ": the run must fail");
  require(outcome.observation->frames.empty(), name + ": no map may be emitted");
  // Rejected either by the operator (its own check) or by the SDK at the aligned join; both are
  // attributed to the operator.
  const auto attributed = std::ranges::find_if(outcome.errors, [](const auto& diagnostic) {
    return diagnostic.detail && diagnostic.detail->operator_path == kPolicyName;
  });
  require(attributed != outcome.errors.end(),
          name + ": no error diagnostic is attributed to " + std::string(kPolicyName));
  for (const auto& diagnostic : outcome.errors) {
    if (is_policy_callback_failure(diagnostic)) {
      require(diagnostic.detail->error.message ==
                  "InferenceToPolicyOp: the model outputs of frame 1 carry no valid capture "
                  "time; every policy map must carry its frame's",
              name + ": unexpected failure \"" + diagnostic.detail->error.message + "\"");
    }
  }
  std::cout << "passed: " << name << " (" << attributed->token << ")\n";
}

}  // namespace

int main() try {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cout << "no CUDA device; skipped\n";
    return 77;  // CTest SKIP_RETURN_CODE
  }
  test_valid();
  test_masks_late();
  test_skipped_frame();
  test_mask_layout();
  test_no_capture_time();
  std::cout << "InferenceToPolicy graph test passed\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "FAIL: " << error.what() << '\n';
  return 1;
}
