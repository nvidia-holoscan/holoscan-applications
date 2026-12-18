// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Runs CaePolicySinkOp in a compiled graph behind a fake policy source and checks how it enforces
// the policy-map contract of use_cases/use_case.hpp. Each scenario is one run with its own dump
// directory:
//   - three good maps: the run completes on request, every map is counted and dumped;
//   - a cell value outside 0..4 in frame 2: the run fails naming frame 2 and the value, after
//     frame 1 was counted and dumped;
//   - frame_ids 1, 3: the run fails at the second map, which should have been frame 2;
//   - a 106x60 map: the run fails at frame 1 naming the width;
//   - a map in host memory: the run fails at frame 1 naming the memory kind.
// The source emits every map exactly as the contract asks (MONO8 ImageT, uint8 data, header with
// the capture time, frame_id, the same capture time in the sample metadata) except for the one
// property a scenario breaks. Each run ends by itself: by the sink's completion request or by the
// failure, so no check depends on timing.

#include <cuda_runtime_api.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <holoscan/time/time_point.hpp>

#include "common/output/policy_sink.hpp"
#include "common/run_progress.hpp"

namespace endo = context_aware_encoding;

namespace {

constexpr std::uint32_t kMapWidth = 107U;
constexpr std::uint32_t kMapHeight = 60U;
constexpr std::size_t kMapCells = std::size_t{kMapWidth} * kMapHeight;
// The source frame the maps describe; only the dump's views use it.
constexpr std::uint32_t kSourceWidth = 214U;
constexpr std::uint32_t kSourceHeight = 120U;
// The cell a scenario overwrites with an out-of-range value.
constexpr std::size_t kBadCell = (30U * kMapWidth) + 50U;
// Longest wait for a run that should end by itself; reaching it is a failure.
constexpr auto kRunDeadline = std::chrono::seconds{60};
constexpr DLDataType kByte{kDLUInt, 8U, 1U};
constexpr const char* kSinkName = "cae_policy_sink";

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

/// One map the source emits.
struct MapSpec {
  std::uint64_t frame_id;
  std::uint32_t width = kMapWidth;
  std::optional<std::uint8_t> bad_value;  // written to kBadCell when set
};

/// Valid policy value of a cell: a pattern that uses every policy.
[[nodiscard]] std::uint8_t cell_value(std::size_t cell, std::uint64_t frame_id) {
  return static_cast<std::uint8_t>((cell + frame_id) % (endo::kMaxPolicyValue + 1U));
}

/// What the source sent, read by the test after the run has ended.
struct Sent {
  std::vector<std::int64_t> capture_ns;  // per emitted map, in order
};

/// Emits the given maps, one per 2 ms, in memory of the given kind.
class FakePolicySourceOp final : public holoscan::Operator<> {
 public:
  FakePolicySourceOp(std::vector<MapSpec> maps, holoscan::MemoryKind memory,
                     std::shared_ptr<Sent> sent)
      : maps_(std::move(maps)), memory_(memory), sent_(std::move(sent)) {}

  holoscan::Output<holoscan::schema::ImageT> policy;

  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(policy, "policy")
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = memory_,
                               .dtype = kByte,
                               .rank = 2U,
                               .strides = holoscan::TensorStridePolicy::kContiguousOnly},
            .bounds = holoscan::tensor_bounds(kMapCells),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        })
        .payload_options(holoscan::PayloadOptions{
            .schema = holoscan::schema_identity<holoscan::schema::ImageT>(),
        });
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = std::chrono::milliseconds{2}});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    if (next_ >= maps_.size()) return {};
    const MapSpec& spec = maps_[next_];
    host_.assign(std::size_t{spec.width} * kMapHeight, 0U);
    for (std::size_t cell = 0; cell < host_.size(); ++cell) {
      host_[cell] = cell_value(cell, spec.frame_id);
    }
    if (spec.bad_value) host_.at(kBadCell) = *spec.bad_value;

    const std::array<std::int64_t, 2> shape{kMapHeight, spec.width};
    auto loan = policy.allocate_tensor(holoscan::TensorLoanRequest{.shape = shape, .dtype = kByte});
    if (!loan) return holoscan::make_unexpected(std::move(loan).error());
    if (memory_ == holoscan::MemoryKind::kHost) {
      auto written = loan->write_host_and_commit([&](const holoscan::TensorOutputWriteGuard& guard)
                                                     -> holoscan::expected<void, holoscan::Error> {
        std::copy(host_.begin(), host_.end(), static_cast<std::uint8_t*>(guard.data()));
        return {};
      });
      if (!written) return holoscan::make_unexpected(std::move(written).error());
    } else {
      auto writer = loan->write(context.cuda_stream());
      if (!writer) return holoscan::make_unexpected(std::move(writer).error());
      // Pageable host source: the copy is staged before cudaMemcpyAsync returns.
      if (cudaMemcpyAsync(writer->data(), host_.data(), host_.size(), cudaMemcpyHostToDevice,
                          context.cuda_stream().get()) != cudaSuccess) {
        return holoscan::make_unexpected(
            holoscan::Error{holoscan::ErrorCode::kFailure, "cannot copy the map to the device"});
      }
      if (auto committed = std::move(*writer).commit(); !committed) {
        return holoscan::make_unexpected(std::move(committed).error());
      }
    }

    // The contract: MONO8, the header carrying the capture time, frame_id and the same capture
    // time in the sample metadata.
    const holoscan::TimePoint capture = context.activation_time();
    holoscan::schema::ImageT image;
    image.width = static_cast<std::int32_t>(spec.width);
    image.height = static_cast<std::int32_t>(kMapHeight);
    image.encoding = holoscan::schema::ImageEncoding_MONO8;
    image.header = std::make_shared<holoscan::schema::HeaderT>();
    image.header->capture_timestamp_ns = capture.timestamp_ns;
    sent_->capture_ns.push_back(capture.timestamp_ns);
    ++next_;
    return policy.emit_tensor(
        std::move(*loan), image,
        holoscan::EmitOptions{.capture_time = capture, .frame_id = spec.frame_id});
  }

 private:
  std::vector<MapSpec> maps_;
  holoscan::MemoryKind memory_;
  std::shared_ptr<Sent> sent_;
  std::size_t next_ = 0U;
  std::vector<std::uint8_t> host_;
};

/// A dump directory that does not exist yet, removed again when the scenario ends.
class DumpDirectory {
 public:
  explicit DumpDirectory(const std::string& scenario)
      : path_(std::filesystem::temp_directory_path() /
              ("cae-policy-sink-test-" + std::to_string(::getpid()) + "-" + scenario)) {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }
  ~DumpDirectory() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }
  DumpDirectory(const DumpDirectory&) = delete;
  DumpDirectory& operator=(const DumpDirectory&) = delete;

  [[nodiscard]] const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

[[nodiscard]] std::vector<std::string> read_lines(const std::filesystem::path& path) {
  std::ifstream input(path);
  require(static_cast<bool>(input), "cannot read " + path.string());
  std::vector<std::string> lines;
  for (std::string line; std::getline(input, line);) lines.push_back(line);
  return lines;
}

/// What a scenario expects.
struct Expectation {
  std::uint32_t policies;  // maps the sink counted
  // Empty: the run completes on the sink's request with no error diagnostic. Otherwise the
  // exact message of the sink's one failing activation, which fails the run.
  std::string failure;
};

struct Scenario {
  std::string name;
  std::vector<MapSpec> maps;
  holoscan::MemoryKind memory;
  Expectation expect;
};

void run_scenario(const Scenario& scenario) {
  const std::string where = scenario.name + ": ";
  const DumpDirectory dump(scenario.name);
  auto sent = std::make_shared<Sent>();
  auto progress = std::make_shared<endo::RunProgress>();
  progress->expected = static_cast<std::uint32_t>(scenario.maps.size());

  holoscan::Graph graph{"policy-sink-test"};
  auto source = graph.op<FakePolicySourceOp>("source", scenario.maps, scenario.memory, sent);
  auto sink = graph.op<endo::CaePolicySinkOp>(
      kSinkName, progress, std::string("sink-test"),
      endo::PolicyMapDescription{.width = kMapWidth,
                                 .height = kMapHeight,
                                 .cells = "test cells",
                                 .config_json = R"({"test": true})"},
      dump.path().string(), kSourceWidth, kSourceHeight);
  graph.add_flow(source->policy, sink->policy,
                 holoscan::ConnectionOptions{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 2U});
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  holoscan::CompileOptions options;
  if (scenario.memory == holoscan::MemoryKind::kCudaDevice) {
    options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
        .operator_path = "source", .output_port = "policy", .device = holoscan::DeviceId{0}});
  }
  const auto plan = holoscan::compile(graph, std::move(options));
  if (!plan.ok()) {
    std::cerr << holoscan::format_diagnostics(plan.diagnostics(), plan.graph()) << '\n';
    throw std::runtime_error(where + "the graph did not compile");
  }
  auto session = holoscan::run_async(plan);
  const bool ended = session.wait_for(kRunDeadline);
  if (!ended) session.request_stop();
  session.wait();
  const auto diagnostics = session.diagnostics();
  if (!diagnostics.empty()) {
    std::cerr << where << "run diagnostics:\n"
              << holoscan::format_diagnostics(diagnostics, plan.graph()) << '\n';
  }
  require(ended, where + "the run did not end by itself");

  // Diagnostics: none with error severity on success; on failure exactly one failed callback,
  // the sink's, with its exact message.
  std::vector<const holoscan::Diagnostic*> callback_failures;
  bool any_error = false;
  for (const auto& diagnostic : diagnostics) {
    if (diagnostic.severity != holoscan::DiagnosticSeverity::kError) continue;
    any_error = true;
    if (diagnostic.token == "RUNTIME_OPERATOR_CALLBACK_FAILED") {
      callback_failures.push_back(&diagnostic);
    }
  }
  const Expectation& expect = scenario.expect;
  if (expect.failure.empty()) {
    require(!any_error, where + "the run reported an error diagnostic");
    require(session.termination() == holoscan::RunTermination::kRequestedCompleted,
            where + "the run must end by the sink's completion request");
  } else {
    require(session.termination() == holoscan::RunTermination::kFailed,
            where + "the run must fail");
    require(callback_failures.size() == 1U, where + "expected exactly one failed callback, got " +
                                                std::to_string(callback_failures.size()));
    const holoscan::Diagnostic& failure = *callback_failures.front();
    require(failure.detail.has_value() && failure.detail->operator_path == kSinkName,
            where + "the failed callback must be the policy sink's");
    require(failure.detail->operation == holoscan::DiagnosticOperation::kCompute,
            where + "the sink must fail in compute()");
    require(failure.detail->error.code == holoscan::ErrorCode::kInvalidArgument,
            where + "the sink must fail with kInvalidArgument");
    require(failure.detail->error.message == expect.failure,
            where + "sink failure \"" + failure.detail->error.message + "\", expected \"" +
                expect.failure + "\"");
  }
  require(progress->policies.load() == expect.policies,
          where + "the sink counted " + std::to_string(progress->policies.load()) +
              " maps, expected " + std::to_string(expect.policies));

  // The dump: created when the run starts, then one line and two files per counted map.
  require(std::filesystem::is_regular_file(dump.path() / "manifest.json"),
          where + "manifest.json is missing");
  require(std::filesystem::is_regular_file(dump.path() / "README.md"),
          where + "README.md is missing");
  const auto lines = read_lines(dump.path() / "frames.jsonl");
  require(lines.size() == expect.policies, where + "frames.jsonl has " +
                                               std::to_string(lines.size()) + " lines, expected " +
                                               std::to_string(expect.policies));
  require(sent->capture_ns.size() >= expect.policies, where + "fewer maps sent than counted");
  for (std::uint32_t i = 0; i < expect.policies; ++i) {
    const std::uint64_t frame = scenario.maps[i].frame_id;
    const std::string prefix =
        "{\"frame_id\": " + std::to_string(frame) +
        ", \"capture_timestamp_ns\": " + std::to_string(sent->capture_ns[i]) + ", ";
    require(lines[i].starts_with(prefix), where + "frames.jsonl line " + std::to_string(i + 1U) +
                                              " is \"" + lines[i] +
                                              "\", expected it to start with \"" + prefix + "\"");
    std::array<char, 32> number{};
    std::snprintf(number.data(), number.size(), "%06llu",
                  static_cast<unsigned long long>(frame));  // NOLINT(runtime/int)
    require(std::filesystem::is_regular_file(dump.path() / "policy" /
                                             ("policy_" + std::string(number.data()) + ".pgm")) &&
                std::filesystem::is_regular_file(dump.path() / "view" /
                                                 ("view_" + std::string(number.data()) + ".png")),
            where + "the map and view of frame " + std::to_string(frame) + " are missing");
  }
  // Nothing is dumped for a map that failed its checks.
  std::size_t dumped = 0U;
  for (const auto& entry : std::filesystem::directory_iterator(dump.path() / "policy")) {
    dumped += entry.is_regular_file() ? 1U : 0U;
  }
  require(dumped == expect.policies, where + std::to_string(dumped) + " maps dumped, expected " +
                                         std::to_string(expect.policies));
  std::cout << "passed: " << scenario.name << '\n';
}

}  // namespace

int main() try {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cout << "no CUDA device; skipped\n";
    return 77;  // CTest SKIP_RETURN_CODE
  }
  using holoscan::MemoryKind;
  const std::vector<Scenario> scenarios{
      {"good",
       {{.frame_id = 1U}, {.frame_id = 2U}, {.frame_id = 3U}},
       MemoryKind::kCudaDevice,
       {.policies = 3U, .failure = {}}},
      {"value_out_of_range",
       {{.frame_id = 1U}, {.frame_id = 2U, .bad_value = std::uint8_t{5U}}, {.frame_id = 3U}},
       MemoryKind::kCudaDevice,
       {.policies = 1U,
        .failure = "CaePolicySinkOp: invalid inference output at frame 2 (policy value 5)"}},
      {"frame_gap",
       {{.frame_id = 1U}, {.frame_id = 3U}},
       MemoryKind::kCudaDevice,
       {.policies = 1U,
        .failure = "CaePolicySinkOp: policy frame_id 3 does not match expected frame 2"}},
      {"narrow_map",
       {{.frame_id = 1U, .width = kMapWidth - 1U}},
       MemoryKind::kCudaDevice,
       {.policies = 0U,
        .failure = "CaePolicySinkOp: malformed policy map at frame 1: width 106, expected 107"}},
      {"host_memory",
       {{.frame_id = 1U}},
       MemoryKind::kHost,
       {.policies = 0U,
        .failure = "CaePolicySinkOp: malformed policy map at frame 1: data is not in CUDA device "
                   "memory"}},
  };
  for (const Scenario& scenario : scenarios) run_scenario(scenario);
  std::cout << "CaePolicySinkOp graph tests passed\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "FAIL: " << error.what() << '\n';
  return 1;
}
