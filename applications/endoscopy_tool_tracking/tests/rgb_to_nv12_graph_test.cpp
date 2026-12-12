// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Runs RgbToNv12Op in a compiled graph whose consumer keeps every NV12 frame it receives until the
// test releases them, as a consumer that retains frames does. Each kept frame holds one of the
// converter's output buffers, so the converter's pool runs out and allocation fails with
// kResourceExhausted; the converter must wait for a buffer to be released instead of failing the
// run. The test first observes that the converter did run out (frames stop reaching the idle
// consumer while the source has sent more), then releases the frames, and checks that every frame
// arrives, in order, with its capture time and expected luma. The release follows the
// observation, so the check does not depend on timing.

#include <cuda_runtime_api.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "../cpp/rgb_to_nv12.hpp"

namespace endo = endoscopy_tool_tracking;

namespace {

constexpr std::uint32_t kWidth = 64U;
constexpr std::uint32_t kHeight = 48U;
constexpr std::uint32_t kFrames = 12U;
/// How long a sent frame must stay pending, with neither count changing, to count as a stall.
constexpr auto kStall = std::chrono::milliseconds{100};
/// Longest wait for the first frame to reach the consumer.
constexpr auto kStartupDeadline = std::chrono::seconds{30};
/// Longest wait for the stall after the first frame; the converter's own wait for a buffer is
/// bounded at 10 s.
constexpr auto kStallDeadline = std::chrono::seconds{5};
constexpr DLDataType kByte{kDLUInt, 8U, 1U};

/// Frame n (0-based) is a uniform grey of 20 * n.
[[nodiscard]] std::uint8_t grey(std::uint32_t frame) {
  return static_cast<std::uint8_t>(20U * frame);
}

/// BT.709 limited-range luma of a grey pixel, rounded as the kernel does.
[[nodiscard]] std::uint8_t expected_luma(std::uint8_t value) {
  return static_cast<std::uint8_t>(16.0F + value * (219.0F / 255.0F) + 0.5F);
}

struct Observation {
  static inline std::mutex mutex;
  static inline std::vector<std::int64_t> sent_capture_ns;
  static inline std::vector<std::int64_t> received_capture_ns;
  static inline std::vector<std::uint8_t> received_luma;
  static inline std::atomic<int> received{0};
  static inline std::atomic<int> sent{0};
  static inline std::atomic<bool> release{false};  // set by the test once it has observed a stall
};

/// Emits kFrames uniform RGB8 frames in host memory, one per millisecond.
class GreySourceOp final : public holoscan::Operator<> {
 public:
  holoscan::Output<holoscan::schema::ImageT> output;

  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(output, "output")
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = holoscan::MemoryKind::kHost,
                               .dtype = kByte,
                               .rank = 3U,
                               .strides = holoscan::TensorStridePolicy::kContiguousOnly},
            .bounds = holoscan::tensor_bounds(std::uint64_t{kWidth} * kHeight * 3U),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        })
        .payload_options(holoscan::PayloadOptions{
            .schema = holoscan::schema_identity<holoscan::schema::ImageT>(),
        });
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = std::chrono::milliseconds{1}});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    if (sent_ >= kFrames) return {};
    const std::array<std::int64_t, 3> shape{kHeight, kWidth, 3};
    auto loan = output.allocate_tensor(holoscan::TensorLoanRequest{.shape = shape, .dtype = kByte});
    if (!loan) return holoscan::make_unexpected(std::move(loan).error());
    const std::uint8_t value = grey(sent_);
    auto written = loan->write_host_and_commit([&](const holoscan::TensorOutputWriteGuard& guard)
                                                   -> holoscan::expected<void, holoscan::Error> {
      std::memset(guard.data(), value, guard.byte_size());
      return {};
    });
    if (!written) return holoscan::make_unexpected(std::move(written).error());
    holoscan::schema::ImageT image;
    image.width = static_cast<std::int32_t>(kWidth);
    image.height = static_cast<std::int32_t>(kHeight);
    image.encoding = holoscan::schema::ImageEncoding_RGB8;
    const holoscan::TimePoint capture = context.activation_time();
    {
      const std::lock_guard lock(Observation::mutex);
      Observation::sent_capture_ns.push_back(capture.timestamp_ns);
    }
    ++sent_;
    auto emitted =
        output.emit_tensor(std::move(*loan), image, holoscan::EmitOptions{.capture_time = capture});
    if (emitted) Observation::sent.fetch_add(1);
    return emitted;
  }

 private:
  std::uint32_t sent_ = 0U;
};

/// Records each NV12 frame's capture time and first luma sample. Keeps every frame it receives,
/// and with them the converter's output buffers, until the test sets Observation::release; a
/// separate thread then releases them, since no further frame can arrive to trigger compute().
class HoldingSinkOp final : public holoscan::Operator<> {
 public:
  ~HoldingSinkOp() override {
    if (releaser_.joinable()) releaser_.join();
  }
  holoscan::Input<holoscan::schema::ImageT> input;

  void setup(holoscan::OperatorSpec& spec) override { spec.input(input, "input").queue_depth(1U); }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{input});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext&) override {
    auto sample = input.receive();
    if (!sample) return holoscan::make_unexpected(std::move(sample).error());
    const holoscan::Tensor& nv12 = *sample->data.data;
    std::vector<std::uint8_t> frame(static_cast<std::size_t>(nv12.nbytes()));
    if (auto copied = nv12.copy_to_host(frame.data(), frame.size()); !copied) {
      return holoscan::make_unexpected(std::move(copied).error());
    }
    const std::uint8_t luma = frame.empty() ? 0U : frame.front();
    {
      const std::lock_guard lock(Observation::mutex);
      Observation::received_capture_ns.push_back(sample->metadata.capture_timestamp_ns);
      Observation::received_luma.push_back(luma);
    }
    const bool first = Observation::received.fetch_add(1) == 0;
    {
      const std::lock_guard lock(kept_mutex_);
      if (keeping_) kept_.push_back(nv12);
    }
    if (first) {
      releaser_ = std::thread([this] {
        // Bounded, so a test that never releases cannot hold the buffers past the converter's wait.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        while (!Observation::release.load() && std::chrono::steady_clock::now() < deadline) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const std::lock_guard lock(kept_mutex_);
        keeping_ = false;
        kept_.clear();
      });
    }
    return {};
  }

 private:
  std::mutex kept_mutex_;
  bool keeping_ = true;
  std::vector<holoscan::Tensor> kept_;
  std::thread releaser_;
};

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main() try {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cout << "no CUDA device; skipped\n";
    return 77;  // CTest SKIP_RETURN_CODE
  }
  holoscan::Graph graph{"rgb-to-nv12-test"};
  auto source = graph.op<GreySourceOp>("source");
  auto nv12 = graph.op<endo::RgbToNv12Op>("rgb_to_nv12", kWidth, kHeight);
  auto sink = graph.op<HoldingSinkOp>("sink");
  // One-deep lossless connections keep the converter's output pool small, so holding one frame in
  // the sink leaves the converter without a free buffer.
  const holoscan::ConnectionOptions lossless{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 1U};
  graph.add_flow(source->output, nv12->input, lossless);
  graph.add_flow(nv12->output, sink->input, lossless);
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  holoscan::CompileOptions options;
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "rgb_to_nv12", .output_port = "output", .device = holoscan::DeviceId{0}});
  const auto plan = holoscan::compile(graph, std::move(options));
  if (!plan.ok()) {
    for (const auto& diagnostic : plan.diagnostics()) {
      std::cerr << "compile: " << diagnostic.token << " required=" << diagnostic.required
                << " provided=" << diagnostic.provided << '\n';
    }
    return 1;
  }
  auto session = holoscan::run_async(plan);
  // Until it is released, the consumer keeps its frames but is idle and accepts every frame it is
  // sent. Frames stop reaching it, while the source has sent more, only if the converter is
  // holding a frame it has no free output buffer for. Wait for that stall, then release.
  int stalled_received = 0;
  int stalled_sent = 0;
  bool stalled = false;
  {
    // The stall window opens at the first delivered frame, so a slow graph start cannot use it up.
    // Both waits end early if the graph stops, so its diagnostics are reported without delay.
    const auto startup_deadline = std::chrono::steady_clock::now() + kStartupDeadline;
    while (session.is_running() && Observation::received.load() == 0 &&
           std::chrono::steady_clock::now() < startup_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const auto stall_deadline = std::chrono::steady_clock::now() + kStallDeadline;
    int last_received = -1;
    int last_sent = -1;
    auto pending_since = std::chrono::steady_clock::now();
    while (session.is_running() && Observation::received.load() > 0 && !stalled &&
           std::chrono::steady_clock::now() < stall_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      const int received = Observation::received.load();
      const int sent = Observation::sent.load();
      const auto now = std::chrono::steady_clock::now();
      // Only time in which a sent frame was pending and neither count moved is a stall: any new
      // frame, sent or received, restarts it.
      if (received != last_received || sent != last_sent || sent <= received) {
        last_received = received;
        last_sent = sent;
        pending_since = now;
      } else if (now - pending_since >= kStall) {
        stalled = true;
        stalled_received = received;
        stalled_sent = sent;
      }
    }
  }
  Observation::release = true;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (session.is_running() && Observation::received.load() < static_cast<int>(kFrames) &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  session.request_stop();
  session.wait();
  for (const auto& diagnostic : session.diagnostics()) {
    std::cerr << "diagnostic: " << diagnostic.token << " required=" << diagnostic.required
              << " provided=" << diagnostic.provided << '\n';
    if (diagnostic.detail) std::cerr << "  " << diagnostic.detail->error.message << '\n';
  }

  require(stalled,
          "the converter never ran out of output buffers: frames kept reaching the "
          "consumer or the source had sent no more (received " +
              std::to_string(Observation::received.load()) + ", sent " +
              std::to_string(Observation::sent.load()) + ")");
  const std::lock_guard lock(Observation::mutex);
  require(Observation::received_luma.size() == kFrames,
          "every frame must arrive: " + std::to_string(Observation::received_luma.size()) + " of " +
              std::to_string(kFrames));
  for (std::uint32_t i = 0; i < kFrames; ++i) {
    require(Observation::received_capture_ns[i] == Observation::sent_capture_ns.at(i),
            "frame " + std::to_string(i) + " arrived out of order or without its capture time");
    const int diff = static_cast<int>(Observation::received_luma[i]) - expected_luma(grey(i));
    require(diff >= -1 && diff <= 1, "frame " + std::to_string(i) + " has luma " +
                                         std::to_string(Observation::received_luma[i]));
  }
  std::cout << "RgbToNv12Op ran out of output buffers (" << stalled_received << " frames held, "
            << stalled_sent << " sent) and waited: " << kFrames
            << " frames in order while the consumer held its output buffers\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "FAIL: " << error.what() << '\n';
  return 1;
}
