/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <unistd.h>

#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/managed_shutdown_signals.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>
#if ENDOSCOPY_ENABLE_VISUALIZATION
#include <holoscan/visualization/holoviz_op.hpp>
#endif

#include "cae_policy.hpp"
#include "cae_policy_sink.hpp"
#include "inference_to_policy.hpp"
#include "lstm_inference_v5.hpp"
#include "run_progress.hpp"
#include "tool_tracking_postprocessor_v5.hpp"
#include "video_preprocessor.hpp"
#include "video_stream_recorder.hpp"
#include "video_stream_replayer.hpp"
#if ENDOSCOPY_ENABLE_CAE_ENCODE
// --cae encode: PolicyMapToDeltaQpOp and VideoEncoderOp's delta-QP input, from holoscan-multimedia.
#include <holoscan/multimedia/policy_map_to_delta_qp_op.hpp>
#include <holoscan/multimedia/video_encoder_op.hpp>

#include "encoded_stream_writer.hpp"
#include "rgb_to_nv12.hpp"
#endif

namespace {
using std::chrono_literals::operator""ms;
using std::chrono_literals::operator""ns;
using std::chrono_literals::operator""s;
namespace endo = endoscopy_tool_tracking;

enum class DisplayMode { Auto, On, Off };
enum class CaeMode { Off, Policy, Encode };
struct Options {
  endo::VideoStreamReplayerParams replay;
  endo::VideoStreamRecorderParams record;
  DisplayMode display{DisplayMode::Auto};
  bool inference{true};
  bool help{false};
  std::string model;
  std::string engine_cache;
  std::uint32_t timeout_seconds{300U};
  CaeMode cae{CaeMode::Off};
  std::string cae_policy_config;  // empty: built-in defaults (same as cae_policy_default.json)
  std::string cae_policy_dump;
  endo::CaePolicyConfig cae_config;
  // --cae encode only.
  bool cae_hevc{true};
  bool cae_encode_settings{false};  // --cae-codec or --cae-qp given
  std::uint32_t cae_qp{28U};        // constant QP of every block whose delta is 0
  std::string cae_output;
  std::string cae_nv12_dump;
};

bool env_set(const char* name) {
  const char* value = std::getenv(name);
  return value && *value;
}

bool parse_bool(std::string_view value, std::string_view option) {
  if (value == "true") return true;
  if (value == "false") return false;
  throw std::invalid_argument(std::string(option) + " requires true or false");
}

std::uint32_t parse_number(std::string_view value, std::string_view option) {
  std::uint32_t result{};
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
  if (error != std::errc() || end != value.data() + value.size()) {
    throw std::invalid_argument(std::string(option) + " requires an unsigned 32-bit integer");
  }
  return result;
}

Options parse_args(int argc, char** argv) {
  Options opts;
  if (const char* data = std::getenv("HOLOSCAN_INPUT_PATH"); data && *data) {
    opts.replay.directory = data;
  } else {
    opts.replay.directory = "data/endoscopy";
  }
  for (int i = 1; i < argc; ++i) {
    const std::string_view option{argv[i]};
    if (option == "--help" || option == "-h") {
      opts.help = true;
      return opts;
    }
    if (i + 1 >= argc) {
      throw std::invalid_argument("missing value for " + std::string(option));
    }
    const std::string_view value{argv[++i]};
    if (option == "--data") {
      opts.replay.directory = value;
    } else if (option == "--model") {
      opts.model = value;
    } else if (option == "--engine-cache") {
      opts.engine_cache = value;
    } else if (option == "--basename") {
      opts.replay.basename = value;
    } else if (option == "--record-dir") {
      opts.record.directory = value;
    } else if (option == "--record-basename") {
      opts.record.basename = value;
    } else if (option == "--count") {
      opts.replay.count = parse_number(value, option);
    } else if (option == "--width") {
      opts.replay.width = parse_number(value, option);
    } else if (option == "--height") {
      opts.replay.height = parse_number(value, option);
    } else if (option == "--period-ms") {
      opts.replay.period_ms = parse_number(value, option);
    } else if (option == "--timeout-seconds") {
      opts.timeout_seconds = parse_number(value, option);
    } else if (option == "--synthetic") {
      opts.replay.synthetic = parse_bool(value, option);
    } else if (option == "--repeat") {
      opts.replay.repeat = parse_bool(value, option);
    } else if (option == "--inference") {
      opts.inference = parse_bool(value, option);
    } else if (option == "--cae") {
      if (value == "off") {
        opts.cae = CaeMode::Off;
      } else if (value == "policy") {
        opts.cae = CaeMode::Policy;
      } else if (value == "encode") {
        opts.cae = CaeMode::Encode;
      } else {
        throw std::invalid_argument("--cae requires off, policy or encode");
      }
    } else if (option == "--cae-policy-config") {
      if (value.empty()) throw std::invalid_argument("--cae-policy-config requires a path");
      opts.cae_policy_config = value;
    } else if (option == "--cae-policy-dump") {
      if (value.empty()) throw std::invalid_argument("--cae-policy-dump requires a path");
      opts.cae_policy_dump = value;
    } else if (option == "--cae-codec") {
      if (value != "h264" && value != "hevc") {
        throw std::invalid_argument("--cae-codec requires h264 or hevc");
      }
      opts.cae_hevc = value == "hevc";
      opts.cae_encode_settings = true;
    } else if (option == "--cae-qp") {
      opts.cae_qp = parse_number(value, option);
      opts.cae_encode_settings = true;
      if (opts.cae_qp > 51U) throw std::invalid_argument("--cae-qp must be 0..51");
    } else if (option == "--cae-output") {
      if (value.empty()) throw std::invalid_argument("--cae-output requires a path");
      opts.cae_output = value;
    } else if (option == "--cae-nv12-dump") {
      if (value.empty()) throw std::invalid_argument("--cae-nv12-dump requires a path");
      opts.cae_nv12_dump = value;
    } else if (option == "--display") {
      opts.display = value == "auto"
                         ? DisplayMode::Auto
                         : (parse_bool(value, option) ? DisplayMode::On : DisplayMode::Off);
    } else {
      throw std::invalid_argument("unknown option: " + std::string(option));
    }
  }
  return opts;
}

void usage(const char* argv0) {
  std::cout
      << "Usage: " << argv0
      << " [options]\n"
         "  --data DIR                 Prepared model and surgical_video.rgb (or "
         "HOLOSCAN_INPUT_PATH)\n"
         "  --count N                  Frames to process; 0 = whole video (default)\n"
         "  --display auto|true|false   Display when a display server is available (default: "
         "auto)\n"
         "  --model FILE               Override tool_loc_convlstm.onnx in the data directory\n"
         "  --engine-cache DIR         TensorRT cache (default: DATA/engines)\n"
         "  --record-dir DIR           Optionally record original RGB input into a new file\n"
         "  --record-basename NAME     Recording stem (default: input)\n"
         "  --basename NAME            Input stream stem (default: surgical_video)\n"
         "  --repeat true|false        Repeat short video until count is reached (default: false)\n"
         "  --period-ms N              Replay period, 1..1000 ms (default: 33)\n"
         "  --timeout-seconds N        Startup/stall allowance beyond twice playback time "
         "(default: 300)\n"
         "  --synthetic true|false     Deterministic test frames; requires a positive count\n"
         "  --inference true|false     Disable only for replay tests (default: true)\n"
         "  --width N --height N       RGB dimensions (default: 854x480; fixed for inference)\n"
         "  --cae off|policy|encode    Content-adaptive encoding (default: off). policy generates\n"
         "                             and validates one policy map per frame; encode also\n"
         "                             converts it to delta-QP and encodes every frame with it\n"
         "                             (needs a build with ENDOSCOPY_ENABLE_CAE_ENCODE)\n"
         "  --cae-policy-config FILE   JSON class-to-policy mapping (default: built-in, same as\n"
         "                             cae_policy_default.json)\n"
         "  --cae-policy-dump DIR      Write per-frame policy maps to a new directory\n"
         "  --cae-output FILE          encode: elementary stream to write (required)\n"
         "  --cae-codec h264|hevc      encode: codec (default: hevc)\n"
         "  --cae-qp N                 encode: constant QP 0..51 before each block's delta\n"
         "                             (default: 28)\n"
         "  --cae-nv12-dump FILE       encode: also write every encoded picture as raw yuv420p\n";
}

// Absolute, with symlinks resolved in the part of the path that exists and ".", ".." removed after
// that, so ".." steps back from where a symlink points, as the kernel does, and two spellings of
// one location compare equal. Relative paths are relative to the working directory, which is the
// build directory under the holoscan CLI.
std::filesystem::path resolve_path(const std::string& path) {
  std::error_code error;
  auto resolved = std::filesystem::absolute(path, error);
  if (!error) resolved = std::filesystem::weakly_canonical(resolved, error);
  if (error) throw std::invalid_argument("cannot resolve " + path + ": " + error.message());
  return resolved;
}

// The policy sink creates the dump directory when the run starts. Check now, without creating
// anything, that the closest existing ancestor is a directory this process can write to.
void require_creatable_directory(const std::filesystem::path& path) {
  std::filesystem::path ancestor = path.parent_path();
  std::error_code error;
  while (!std::filesystem::exists(ancestor, error) && ancestor.has_relative_path()) {
    ancestor = ancestor.parent_path();
  }
  if (!std::filesystem::is_directory(ancestor, error) ||
      ::access(ancestor.c_str(), W_OK | X_OK) != 0) {
    throw std::invalid_argument("cannot create policy dump directory " + path.string() + ": " +
                                ancestor.string() + " is not a writable directory");
  }
}

void validate(Options& opts) {
  // CAE option combinations need no files, so report them before any data check.
#if !ENDOSCOPY_ENABLE_CAE_ENCODE
  if (opts.cae == CaeMode::Encode) {
    throw std::invalid_argument(
        "--cae encode requires holoscan-multimedia Delta-QP encoding, which is not available in "
        "this build; use --cae policy");
  }
#endif
  if (opts.cae == CaeMode::Off &&
      (!opts.cae_policy_config.empty() || !opts.cae_policy_dump.empty())) {
    throw std::invalid_argument(
        "--cae-policy-config and --cae-policy-dump require --cae policy or encode");
  }
  if (opts.cae != CaeMode::Off && !opts.inference) {
    throw std::invalid_argument("--cae policy and encode require --inference true");
  }
  if (opts.cae != CaeMode::Encode &&
      (!opts.cae_output.empty() || !opts.cae_nv12_dump.empty() || opts.cae_encode_settings)) {
    throw std::invalid_argument(
        "--cae-output, --cae-nv12-dump, --cae-codec and --cae-qp require --cae encode");
  }
  if (opts.cae == CaeMode::Encode) {
    if (opts.cae_output.empty()) throw std::invalid_argument("--cae encode requires --cae-output");
    for (const auto& path : {opts.cae_output, opts.cae_nv12_dump}) {
      if (!path.empty() && std::filesystem::exists(path)) {
        throw std::invalid_argument("output already exists: " + path);
      }
    }
    if (!opts.cae_nv12_dump.empty() &&
        resolve_path(opts.cae_output) == resolve_path(opts.cae_nv12_dump)) {
      throw std::invalid_argument("--cae-output and --cae-nv12-dump name the same file: " +
                                  resolve_path(opts.cae_output).string());
    }
  }
  auto& p = opts.replay;
  if (!p.width || p.width > 854 || !p.height || p.height > 480) {
    throw std::invalid_argument("--width must be 1..854 and --height must be 1..480");
  }
  if (!p.period_ms || p.period_ms > 1000 || !opts.timeout_seconds) {
    throw std::invalid_argument("--period-ms must be 1..1000 and --timeout-seconds positive");
  }
  for (const auto& name : {p.basename, opts.record.basename}) {
    if (name.empty() || name == "." || name == ".." ||
        std::filesystem::path(name).filename() != name) {
      throw std::invalid_argument(
          "basenames must be nonempty filenames without directory components");
    }
  }
  if (opts.model.empty()) {
    opts.model = (std::filesystem::path(p.directory) / "tool_loc_convlstm.onnx").string();
  }
  if (opts.engine_cache.empty()) {
    opts.engine_cache = (std::filesystem::path(p.directory) / "engines").string();
  }
  if (opts.inference && !std::filesystem::is_regular_file(opts.model)) {
    throw std::invalid_argument("model is missing: " + opts.model + "; run prepare_data.py first");
  }
  if (opts.inference && (p.width != 854 || p.height != 480)) {
    throw std::invalid_argument("the tracking model requires 854x480 RGB input");
  }
  if (p.synthetic) {
    if (!p.count) throw std::invalid_argument("--synthetic true requires --count > 0");
  } else {
    const auto path = std::filesystem::path(p.directory) / (p.basename + ".rgb");
    std::error_code error;
    const auto bytes = std::filesystem::file_size(path, error);
    const auto frame_bytes = std::uint64_t{p.width} * p.height * 3;
    if (error) throw std::invalid_argument("cannot read RGB video: " + path.string());
    if (!bytes || bytes % frame_bytes) {
      throw std::invalid_argument("RGB video must contain a positive whole number of frames");
    }
    const auto frames = bytes / frame_bytes;
    if (frames > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument("RGB video exceeds supported frame count");
    }
    if (!p.count) p.count = static_cast<std::uint32_t>(frames);
    if (!p.repeat && p.count > frames) {
      throw std::invalid_argument("--count exceeds video length; use --repeat true to loop");
    }
  }
  if (opts.cae != CaeMode::Off) {
    if (!opts.cae_policy_config.empty()) {
      opts.cae_config = endo::load_cae_policy_config(opts.cae_policy_config);
    }
    if (!opts.cae_policy_dump.empty()) {
      // Resolved (see resolve_path) and without a trailing separator, so the checks below, every
      // message, the startup line and the sink all use the directory the path names.
      auto dump = resolve_path(opts.cae_policy_dump);
      if (!dump.has_filename()) dump = dump.parent_path();
      opts.cae_policy_dump = dump.string();
      if (std::filesystem::exists(opts.cae_policy_dump)) {
        throw std::invalid_argument("policy dump directory already exists: " +
                                    opts.cae_policy_dump);
      }
      require_creatable_directory(opts.cae_policy_dump);
    }
  }
  if (!opts.record.directory.empty()) {
    const auto path =
        std::filesystem::path(opts.record.directory) / (opts.record.basename + ".rgb");
    if (std::filesystem::exists(path)) {
      throw std::invalid_argument("recording already exists: " + path.string());
    }
  }
}

class TrackingSinkOp final : public holoscan::Operator<> {
 public:
  explicit TrackingSinkOp(std::shared_ptr<endo::RunProgress> progress)
      : progress_(std::move(progress)) {}
  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(mask, "mask").queue_depth(2U);
    spec.input(crosses, "crosses").queue_depth(2U);
  }
  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnAligned{
        .ports = holoscan::PortList{std::vector<holoscan::PortRef>{mask, crosses}}, .window = 0ns});
    result.input(mask, holoscan::Exact{});
    result.input(crosses, holoscan::Exact{});
    return result;
  }
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    auto image = mask.receive_data();
    auto geometry = crosses.receive_data();
    if (!image) return holoscan::make_unexpected(std::move(image).error());
    if (!geometry) return holoscan::make_unexpected(std::move(geometry).error());
    if (!image->data) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kInvalidArgument, "tracking mask has no tensor"});
    }
    auto ready = image->data->synchronize_for_host();
    if (!ready) return holoscan::make_unexpected(std::move(ready).error());
    progress_->tracked.fetch_add(1U);
    progress_->finish_if_ready(context);
    return {};
  }
  holoscan::Input<holoscan::schema::ImageT> mask;
  holoscan::Input<holoscan::Tensor> crosses;

 private:
  std::shared_ptr<endo::RunProgress> progress_;
};

int execute(const Options& opts) {
  // Establish signal ownership before TensorRT/CUDA create participant threads.
  auto signals = holoscan::ManagedShutdownSignals::create();
  if (!signals) throw std::runtime_error(signals.error().message);
  const bool display_available =
      env_set("DISPLAY") || (env_set("WAYLAND_DISPLAY") && env_set("XDG_RUNTIME_DIR"));
  bool display =
      opts.display == DisplayMode::On ||
      (opts.display == DisplayMode::Auto && display_available && ENDOSCOPY_ENABLE_VISUALIZATION);
  if (display && (!ENDOSCOPY_ENABLE_VISUALIZATION || !display_available)) {
    throw std::invalid_argument(
        "--display true requires a visualization-enabled build and a display server");
  }
  auto progress = std::make_shared<endo::RunProgress>();
  progress->expected = opts.replay.count;
  progress->inference = opts.inference;
  progress->cae_policy = opts.cae != CaeMode::Off;
  progress->cae_encode = opts.cae == CaeMode::Encode;
  holoscan::Graph graph{"endoscopy-tool-tracking"};
  auto source = graph.op<endo::VideoStreamReplayerOp>("replayer");
  source.set_params(opts.replay);
  auto recorder = graph.op<endo::VideoStreamRecorderOp>("input_sink", progress);
  recorder.set_params(opts.record);
  const holoscan::ConnectionOptions lossless{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 2U};
  graph.add_flow(source->output, recorder->input, lossless);
  std::optional<holoscan::OperatorHandle<endo::ToolTrackingPostprocessorOp>> post;
  if (opts.inference) {
    auto pre = graph.op<endo::VideoPreprocessorOp>("video_preprocessor");
    pre.set_params(
        endo::VideoPreprocessorParams{.width = opts.replay.width, .height = opts.replay.height});
    auto infer = graph.op<endo::LstmInferenceOp>("lstm_inference");
    infer.set_params(
        endo::LstmInferenceParams{.model_path = opts.model, .engine_cache_dir = opts.engine_cache});
    post.emplace(graph.op<endo::ToolTrackingPostprocessorOp>("postprocessor"));
    auto sink = graph.op<TrackingSinkOp>("tracking_sink", progress);
    graph.add_flow(source->output, pre->input, lossless);
    graph.add_flow(pre->output, infer->source_video, lossless);
    graph.add_flow(infer->probs, (*post)->probs, lossless);
    graph.add_flow(infer->scaled_coords, (*post)->scaled_coords, lossless);
    graph.add_flow(infer->binary_masks, (*post)->binary_masks, lossless);
    graph.add_flow((*post)->mask, sink->mask, lossless);
    graph.add_flow((*post)->crosses, sink->crosses, lossless);
    if (opts.cae != CaeMode::Off) {
      // Fork the raw model outputs; the display overlay never feeds policy generation.
      auto policy_op = graph.op<endo::InferenceToPolicyOp>("inference_to_policy");
      policy_op.set_params(endo::make_inference_to_policy_params(opts.cae_config));
      auto policy_sink = graph.op<endo::CaePolicySinkOp>("cae_policy_sink", progress,
                                                         opts.cae_config, opts.cae_policy_dump,
                                                         opts.replay.width, opts.replay.height);
      graph.add_flow(infer->probs, policy_op->probs, lossless);
      graph.add_flow(infer->binary_masks, policy_op->binary_masks, lossless);
      graph.add_flow(policy_op->policy, policy_sink->policy, lossless);
      std::cout << "endoscopy_tool_tracking: cae="
                << (opts.cae == CaeMode::Encode ? "encode " : "policy ")
                << endo::describe(opts.cae_config);
      if (!opts.cae_policy_dump.empty()) std::cout << " dump=" << opts.cae_policy_dump;
      std::cout << '\n';
#if ENDOSCOPY_ENABLE_CAE_ENCODE
      if (opts.cae == CaeMode::Encode) {
        // Two branches meet at the encoder:
        //   replayer RGB -> RgbToNv12Op -> encoder.frame
        //   replayer RGB -> preprocessor -> LSTM -> InferenceToPolicyOp -> PolicyMapToDeltaQpOp
        //     -> encoder.delta_qp
        // The encoder pairs them by arrival order: every connection is lossless and each branch
        // yields exactly one sample per replayed frame, in order, so the n-th frame meets the
        // n-th map. The converter's grid is in device memory; the encoder copies it to the host
        // for NVENC itself.
        namespace mm = holoscan::multimedia;
        const auto width = opts.replay.width;
        const auto height = opts.replay.height;
        auto nv12 = graph.op<endo::RgbToNv12Op>("rgb_to_nv12", width, height, opts.cae_nv12_dump);
        auto converter = graph.op<mm::PolicyMapToDeltaQpOp>(
            "delta_qp_converter", opts.cae_hevc ? mm::DeltaQpCodec::kHEVC : mm::DeltaQpCodec::kH264,
            width, height, mm::DeltaQpLayout::kPacked);
        auto encoder = graph.op<mm::VideoEncoderOp>("video_encoder", mm::DeltaQpInput::kMap);
        encoder.set_params(mm::VideoEncoderOpParams{
            .codec = opts.cae_hevc ? mm::EncoderCodec::kHEVC : mm::EncoderCodec::kH264,
            .width = static_cast<std::uint32_t>(width),
            .height = static_cast<std::uint32_t>(height),
            .target_quality = static_cast<std::uint8_t>(opts.cae_qp)});
        auto writer =
            graph.op<endo::EncodedStreamWriterOp>("encoded_stream", progress, opts.cae_output);
        // A frame reaches the encoder long before its map, which goes through inference. Both
        // encoder inputs get a 16-deep lossless connection to absorb that lag; the connection's
        // depth overrides the encoder's default input depth of 1, and RgbToNv12Op's output pool
        // is sized from it.
        const holoscan::ConnectionOptions pairing{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                                  .queue_depth = 16U};
        graph.add_flow(source->output, nv12->input, lossless);
        graph.add_flow(nv12->output, encoder->frame, pairing);
        graph.add_flow(policy_op->policy, converter->policy(), lossless);
        graph.add_flow(converter->delta_qp(), encoder->delta_qp, pairing);
        graph.add_flow(encoder->packets, writer->packets, lossless);
        std::cout << "endoscopy_tool_tracking: cae=encode codec="
                  << (opts.cae_hevc ? "hevc" : "h264") << " qp=" << opts.cae_qp
                  << " output=" << opts.cae_output << '\n';
      }
#endif
    }
  }
#if ENDOSCOPY_ENABLE_VISUALIZATION
  if (display) {
    namespace viz = holoscan::visualization;
    viz::LayerStack layers;
    layers.add_image_layer("video", viz::ImageLayerDesc{.format = viz::ImageFormat::kR8G8B8Unorm,
                                                        .max_width = opts.replay.width,
                                                        .max_height = opts.replay.height});
    if (opts.inference) {
      layers.add_image_layer("mask", viz::ImageLayerDesc{.format = viz::ImageFormat::kR8G8B8A8Unorm,
                                                         .max_width = 107U,
                                                         .max_height = 60U});
      layers.add_geometry_layer(
          "crosses", viz::GeometryLayerDesc{.topologies = {viz::GeometryTopology::kCrossList},
                                            .max_primitives = 7U,
                                            .default_line_width = 4.0F});
    }
    auto visualizer =
        graph.op<viz::HolovizOp>("holoviz", std::move(layers),
                                 viz::WindowSinkDesc{.title = "Endoscopy Tool Tracking",
                                                     .width = opts.replay.width,
                                                     .height = opts.replay.height},
                                 viz::FrameTrigger{viz::LayerTrigger{0}}, 1s);
    const holoscan::ConnectionOptions latest{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                             .queue_depth = 1U};
    graph.add_flow(source->output, visualizer->image_layer_input(0), latest);
    if (post) {
      graph.add_flow((*post)->mask, visualizer->image_layer_input(1), latest);
      graph.add_flow((*post)->crosses, visualizer->tensor_layer_input(2), latest);
    }
  }
#endif
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  holoscan::CompileOptions compile_options;
  if (opts.inference) {
    for (const auto& [op, port] :
         std::array<std::pair<std::string, std::string>, 5>{{{"video_preprocessor", "source_video"},
                                                             {"lstm_inference", "probs"},
                                                             {"lstm_inference", "scaled_coords"},
                                                             {"lstm_inference", "binary_masks"},
                                                             {"postprocessor", "mask"}}}) {
      compile_options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
          .operator_path = op, .output_port = port, .device = holoscan::DeviceId{0}});
    }
    if (opts.cae != CaeMode::Off) {
      compile_options.deployment.bind_tensor_output_device(
          holoscan::TensorOutputDevicePlacement{.operator_path = "inference_to_policy",
                                                .output_port = "policy",
                                                .device = holoscan::DeviceId{0}});
    }
    if (opts.cae == CaeMode::Encode) {
      for (const auto& [op, port] : std::array<std::pair<std::string, std::string>, 2>{
               {{"rgb_to_nv12", "output"}, {"delta_qp_converter", "delta_qp"}}}) {
        compile_options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
            .operator_path = op, .output_port = port, .device = holoscan::DeviceId{0}});
      }
    }
  }
  const auto plan = holoscan::compile(graph, std::move(compile_options));
  if (!plan.ok()) {
    for (const auto& diagnostic : plan.diagnostics()) {
      std::cerr << "compile: " << diagnostic.token << " required=" << diagnostic.required
                << " provided=" << diagnostic.provided << '\n';
    }
    if (env_set("ENDOSCOPY_DEBUG_PLAN")) std::cerr << plan.json() << '\n';
    return 1;
  }
  auto session = holoscan::run_async(plan, *signals);
  const auto timeout = std::chrono::seconds(opts.timeout_seconds) +
                       std::chrono::milliseconds(2LL * opts.replay.count * opts.replay.period_ms);
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (session.is_running() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(10ms);
  }
  const bool finished = !session.is_running();
  if (!finished) {
    std::cerr << "pipeline timed out\n";
    session.request_stop();
  }
  session.wait();
  for (const auto& diag : session.diagnostics()) {
    std::cerr << "diagnostic: " << diag.token << " required=" << diag.required
              << " provided=" << diag.provided << '\n';
  }
  const bool passed = finished && session.diagnostics().empty() &&
                      session.termination() == holoscan::RunTermination::kRequestedCompleted &&
                      progress->consumed == opts.replay.count &&
                      (!opts.inference || progress->tracked == opts.replay.count) &&
                      (opts.cae == CaeMode::Off || progress->policies == opts.replay.count) &&
                      (opts.cae != CaeMode::Encode || progress->encoded == opts.replay.count);
  std::cout << "endoscopy_tool_tracking: expected=" << opts.replay.count
            << " consumed=" << progress->consumed.load() << " tracked=" << progress->tracked.load()
            << " inference=" << (opts.inference ? "on" : "off")
            << " verdict=" << (passed ? "PASS" : "FAIL") << '\n';
  if (opts.cae != CaeMode::Off) {
    // Separate line so the established summary above is unchanged in every mode.
    std::cout << "endoscopy_tool_tracking: cae="
              << (opts.cae == CaeMode::Encode ? "encode" : "policy")
              << " policies=" << progress->policies.load();
    if (opts.cae == CaeMode::Encode) std::cout << " encoded=" << progress->encoded.load();
    std::cout << " verdict=" << (passed ? "PASS" : "FAIL") << '\n';
  }
  return passed ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) try {
  auto opts = parse_args(argc, argv);
  if (opts.help) {
    usage(argv[0]);
    return 0;
  }
  validate(opts);
  return execute(opts);
} catch (const std::invalid_argument& error) {
  std::cerr << "error: " << error.what() << '\n';
  return 2;
} catch (const std::exception& error) {
  std::cerr << "error: " << error.what() << '\n';
  return 1;
}
