// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Runs RgbToNv12Op in compiled graphs.
//
// Pool exhaustion: the consumer keeps every NV12 frame it receives until the test releases them,
// as a consumer that retains frames does. Each kept frame holds one of the converter's output
// buffers, so the converter's pool runs out and allocation fails with kResourceExhausted; the
// converter must wait for a buffer to be released instead of failing the run. The test first
// observes that the converter did run out (frames stop reaching the idle consumer while the source
// has sent more), then releases the frames, and checks that every frame arrives, in order, with
// its capture time, the NV12 encoding, the documented plane layouts and the expected luma and
// chroma in every sample, and that the run reports no error. The release follows the observation,
// so the check does not depend on timing.
//
// Missing capture time: a frame without one fails the run with RgbToNv12Op's message, because
// VideoEncoderOp requires a capture time on every frame and none is substituted.

#include <cuda_runtime_api.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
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

#include "common/encoding_pipeline/rgb_to_nv12.hpp"

namespace endo = context_aware_encoding;

namespace {

constexpr std::uint32_t kWidth = 64U;
constexpr std::uint32_t kHeight = 48U;
constexpr std::uint32_t kChromaHeight = (kHeight + 1U) / 2U;
constexpr std::uint32_t kFrames = 12U;
/// How long a sent frame must stay pending, with neither count changing, to count as a stall.
constexpr auto kStall = std::chrono::milliseconds{100};
/// Longest wait for the first frame to reach the consumer.
constexpr auto kStartupDeadline = std::chrono::seconds{30};
/// Longest wait for the stall after the first frame; the converter's own wait for a buffer is
/// bounded at 10 s.
constexpr auto kStallDeadline = std::chrono::seconds{5};
/// Longest wait for a run that should end by itself; reaching it is a failure.
constexpr auto kRunDeadline = std::chrono::seconds{60};
constexpr DLDataType kByte{kDLUInt, 8U, 1U};
constexpr const char* kConverterName = "rgb_to_nv12";

struct Rgb {
  std::uint8_t r, g, b;
};

/// Frame n (0-based) is one uniform colour; red rises and blue falls frame by frame, so luma and
/// both chroma planes differ from frame to frame and from grey.
[[nodiscard]] Rgb colour(std::uint32_t frame) {
  return {static_cast<std::uint8_t>(20U * frame), 128U,
          static_cast<std::uint8_t>(255U - 20U * frame)};
}

[[nodiscard]] std::uint8_t to_byte(double value) {
  return static_cast<std::uint8_t>(std::fmin(std::fmax(value + 0.5, 0.0), 255.0));
}

/// BT.709 limited range of one uniform colour: Y, Cb, Cr.
[[nodiscard]] std::array<std::uint8_t, 3> expected_ycbcr(Rgb c) {
  const double y = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
  return {to_byte(16.0 + y * (219.0 / 255.0)),
          to_byte(128.0 + (c.b - y) / 1.8556 * (224.0 / 255.0)),
          to_byte(128.0 + (c.r - y) / 1.5748 * (224.0 / 255.0))};
}

/// One NV12 frame as the consumer received it.
struct Received {
  std::int64_t capture_ns{};
  std::int32_t width{};
  std::int32_t height{};
  holoscan::schema::ImageEncoding encoding{};
  std::vector<holoscan::schema::ImagePlaneLayout> planes;
  std::vector<std::uint8_t> bytes;  // the whole tensor
};

struct Observation {
  static inline std::mutex mutex;
  static inline std::vector<std::int64_t> sent_capture_ns;
  static inline std::vector<Received> frames;
  static inline std::atomic<int> received{0};
  static inline std::atomic<int> sent{0};
  static inline std::atomic<bool> release{false};  // set by the test once it has observed a stall
};

/// Emits `frames` uniform RGB8 frames in host memory, one per millisecond, with or without a
/// capture time.
class ColourSourceOp final : public holoscan::Operator<> {
 public:
  ColourSourceOp(std::uint32_t frames, bool capture_time)
      : frames_(frames), capture_time_(capture_time) {}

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
    if (sent_ >= frames_) return {};
    const std::array<std::int64_t, 3> shape{kHeight, kWidth, 3};
    auto loan = output.allocate_tensor(holoscan::TensorLoanRequest{.shape = shape, .dtype = kByte});
    if (!loan) return holoscan::make_unexpected(std::move(loan).error());
    const Rgb rgb = colour(sent_);
    auto written = loan->write_host_and_commit([&](const holoscan::TensorOutputWriteGuard& guard)
                                                   -> holoscan::expected<void, holoscan::Error> {
      auto* bytes = static_cast<std::uint8_t*>(guard.data());
      for (std::size_t pixel = 0; pixel < guard.byte_size() / 3U; ++pixel) {
        bytes[3U * pixel] = rgb.r;
        bytes[3U * pixel + 1U] = rgb.g;
        bytes[3U * pixel + 2U] = rgb.b;
      }
      return {};
    });
    if (!written) return holoscan::make_unexpected(std::move(written).error());
    holoscan::schema::ImageT image;
    image.width = static_cast<std::int32_t>(kWidth);
    image.height = static_cast<std::int32_t>(kHeight);
    image.encoding = holoscan::schema::ImageEncoding_RGB8;
    holoscan::EmitOptions emit{};
    if (capture_time_) {
      emit.capture_time = context.activation_time();
      const std::lock_guard lock(Observation::mutex);
      Observation::sent_capture_ns.push_back(emit.capture_time->timestamp_ns);
    }
    ++sent_;
    auto emitted = output.emit_tensor(std::move(*loan), image, emit);
    if (emitted) Observation::sent.fetch_add(1);
    return emitted;
  }

 private:
  std::uint32_t frames_;
  bool capture_time_;
  std::uint32_t sent_ = 0U;
};

/// Records each NV12 frame. Keeps every frame it receives, and with them the converter's output
/// buffers, until the test sets Observation::release; a separate thread then releases them, since
/// no further frame can arrive to trigger compute().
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
    if (!sample->data.data) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kInvalidArgument, "NV12 frame without data"});
    }
    const holoscan::Tensor& nv12 = *sample->data.data;
    Received frame{.capture_ns = sample->metadata.capture_timestamp_ns,
                   .width = sample->data.width,
                   .height = sample->data.height,
                   .encoding = sample->data.encoding,
                   .planes = sample->data.plane_layouts,
                   .bytes = std::vector<std::uint8_t>(static_cast<std::size_t>(nv12.nbytes()))};
    if (auto copied = nv12.copy_to_host(frame.bytes.data(), frame.bytes.size()); !copied) {
      return holoscan::make_unexpected(std::move(copied).error());
    }
    {
      const std::lock_guard lock(Observation::mutex);
      Observation::frames.push_back(std::move(frame));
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

/// Counts the frames it receives; for the run that must fail before any frame is converted.
class CountingSinkOp final : public holoscan::Operator<> {
 public:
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
    Observation::received.fetch_add(1);
    return {};
  }
};

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

/// The converter's output is bound to CUDA device 0, as in the application.
[[nodiscard]] holoscan::CompileOptions compile_options() {
  holoscan::CompileOptions options;
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = kConverterName, .output_port = "output", .device = holoscan::DeviceId{0}});
  return options;
}

/// Plane layouts and every sample of frame i.
void check_frame(std::uint32_t i, const Received& got) {
  const std::string name = "frame " + std::to_string(i);
  require(got.width == static_cast<std::int32_t>(kWidth) &&
              got.height == static_cast<std::int32_t>(kHeight),
          name + " has the wrong size");
  require(got.encoding == holoscan::schema::ImageEncoding_NV12, name + " is not NV12");
  // Two planes in one allocation: luma rows padded to a multiple of 256 bytes, then the
  // interleaved CbCr plane directly after it at the same pitch.
  require(got.planes.size() == 2U, name + " must describe two planes");
  const std::uint64_t pitch = got.planes[0].row_stride_bytes();
  require(pitch >= kWidth && pitch % endo::RgbToNv12Op::kRowAlignment == 0U,
          name + " luma pitch " + std::to_string(pitch) + " is not a multiple of 256");
  require(got.planes[0].offset_bytes() == 0U && got.planes[0].size_bytes() == pitch * kHeight,
          name + " luma plane layout");
  require(got.planes[1].offset_bytes() == pitch * kHeight &&
              got.planes[1].row_stride_bytes() == pitch &&
              got.planes[1].size_bytes() == pitch * kChromaHeight,
          name + " chroma plane layout");
  require(got.bytes.size() == pitch * (kHeight + kChromaHeight),
          name + " tensor holds " + std::to_string(got.bytes.size()) + " bytes");

  // The kernel computes in float, the reference in double: allow 1 either way.
  const auto [y, cb, cr] = expected_ycbcr(colour(i));
  auto near = [](std::uint8_t value, std::uint8_t want) { return std::abs(value - want) <= 1; };
  for (std::uint32_t row = 0; row < kHeight; ++row) {
    for (std::uint32_t x = 0; x < kWidth; ++x) {
      const std::uint8_t value = got.bytes[row * pitch + x];
      require(near(value, y), name + " luma (" + std::to_string(x) + ", " + std::to_string(row) +
                                  ") is " + std::to_string(value) + ", expected " +
                                  std::to_string(y));
    }
  }
  const std::uint64_t chroma = got.planes[1].offset_bytes();
  for (std::uint32_t row = 0; row < kChromaHeight; ++row) {
    for (std::uint32_t pair = 0; pair < (kWidth + 1U) / 2U; ++pair) {
      const std::uint8_t got_cb = got.bytes[chroma + row * pitch + 2U * pair];
      const std::uint8_t got_cr = got.bytes[chroma + row * pitch + 2U * pair + 1U];
      require(near(got_cb, cb) && near(got_cr, cr),
              name + " chroma pair (" + std::to_string(pair) + ", " + std::to_string(row) +
                  ") is (" + std::to_string(got_cb) + ", " + std::to_string(got_cr) +
                  "), expected (" + std::to_string(cb) + ", " + std::to_string(cr) + ")");
    }
  }
}

void test_waits_for_output_buffers() {
  holoscan::Graph graph{"rgb-to-nv12-test"};
  auto source = graph.op<ColourSourceOp>("source", kFrames, true);
  auto nv12 = graph.op<endo::RgbToNv12Op>(kConverterName, kWidth, kHeight);
  auto sink = graph.op<HoldingSinkOp>("sink");
  // One-deep lossless connections keep the converter's output pool small, so holding one frame in
  // the sink leaves the converter without a free buffer.
  const holoscan::ConnectionOptions lossless{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 1U};
  graph.add_flow(source->output, nv12->input, lossless);
  graph.add_flow(nv12->output, sink->input, lossless);
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  const auto plan = holoscan::compile(graph, compile_options());
  if (!plan.ok()) {
    std::cerr << holoscan::format_diagnostics(plan.diagnostics(), plan.graph()) << '\n';
    throw std::runtime_error("the graph did not compile");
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
  const auto diagnostics = session.diagnostics();
  if (!diagnostics.empty()) {
    std::cerr << "run diagnostics:\n"
              << holoscan::format_diagnostics(diagnostics, plan.graph()) << '\n';
  }

  require(stalled,
          "the converter never ran out of output buffers: frames kept reaching the "
          "consumer or the source had sent no more (received " +
              std::to_string(Observation::received.load()) + ", sent " +
              std::to_string(Observation::sent.load()) + ")");
  // Warnings preserve evidence; an error would mean the converter failed instead of waiting.
  for (const auto& diagnostic : diagnostics) {
    require(diagnostic.severity != holoscan::DiagnosticSeverity::kError,
            "the run reported the error " + diagnostic.token);
  }
  const std::lock_guard lock(Observation::mutex);
  require(Observation::frames.size() == kFrames,
          "every frame must arrive: " + std::to_string(Observation::frames.size()) + " of " +
              std::to_string(kFrames));
  for (std::uint32_t i = 0; i < kFrames; ++i) {
    require(Observation::frames[i].capture_ns == Observation::sent_capture_ns.at(i),
            "frame " + std::to_string(i) + " arrived out of order or without its capture time");
    check_frame(i, Observation::frames[i]);
  }
  std::cout << "RgbToNv12Op ran out of output buffers (" << stalled_received << " frames held, "
            << stalled_sent << " sent) and waited: " << kFrames
            << " NV12 frames in order while the consumer held its output buffers\n";
}

void test_rejects_missing_capture_time() {
  Observation::received = 0;
  holoscan::Graph graph{"rgb-to-nv12-no-capture-time-test"};
  auto source = graph.op<ColourSourceOp>("source", 1U, false);
  auto nv12 = graph.op<endo::RgbToNv12Op>(kConverterName, kWidth, kHeight);
  auto sink = graph.op<CountingSinkOp>("sink");
  const holoscan::ConnectionOptions lossless{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 1U};
  graph.add_flow(source->output, nv12->input, lossless);
  graph.add_flow(nv12->output, sink->input, lossless);
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  const auto plan = holoscan::compile(graph, compile_options());
  if (!plan.ok()) {
    std::cerr << holoscan::format_diagnostics(plan.diagnostics(), plan.graph()) << '\n';
    throw std::runtime_error("the graph without capture times did not compile");
  }
  auto session = holoscan::run_async(plan);
  const bool ended = session.wait_for(kRunDeadline);
  if (!ended) session.request_stop();
  session.wait();
  const auto diagnostics = session.diagnostics();
  if (!diagnostics.empty()) {
    std::cerr << "run diagnostics (a failure is expected):\n"
              << holoscan::format_diagnostics(diagnostics, plan.graph()) << '\n';
  }
  require(ended, "a frame without capture time did not end the run");
  require(session.termination() == holoscan::RunTermination::kFailed,
          "a frame without capture time must fail the run");
  require(Observation::received.load() == 0, "no NV12 frame may be emitted");
  const std::string expected =
      "RgbToNv12Op: frame 1 carries no valid capture time, which VideoEncoderOp requires";
  int failures = 0;
  for (const auto& diagnostic : diagnostics) {
    if (diagnostic.severity != holoscan::DiagnosticSeverity::kError ||
        diagnostic.token != "RUNTIME_OPERATOR_CALLBACK_FAILED") {
      continue;
    }
    ++failures;
    require(diagnostic.detail && diagnostic.detail->operator_path == kConverterName &&
                diagnostic.detail->operation == holoscan::DiagnosticOperation::kCompute,
            "the failed callback must be RgbToNv12Op's compute()");
    require(diagnostic.detail->error.code == holoscan::ErrorCode::kInvalidArgument,
            "a missing capture time must fail with kInvalidArgument");
    require(diagnostic.detail->error.message == expected,
            "failure \"" + diagnostic.detail->error.message + "\", expected \"" + expected + "\"");
  }
  require(failures == 1, "expected exactly one failed callback, got " + std::to_string(failures));
  std::cout << "RgbToNv12Op rejected a frame without capture time\n";
}

}  // namespace

int main() try {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cout << "no CUDA device; skipped\n";
    return 77;  // CTest SKIP_RETURN_CODE
  }
  test_waits_for_output_buffers();
  test_rejects_missing_capture_time();
  std::cout << "RgbToNv12Op graph tests passed\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "FAIL: " << error.what() << '\n';
  return 1;
}
