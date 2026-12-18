/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Context-aware encoding (CAE): one application, several use cases.
//
// The use case chosen with --use-case turns the replayed RGB frames into one policy map per frame.
// The rest of the graph is shared: the policy sink checks (and optionally dumps) every map, and
// with --cae encode the shared encoding pipeline encodes every frame with its map.
//
//   replayer RGB -> [use case] -> policy map -> CaePolicySinkOp
//                                            -> PolicyMapToDeltaQpOp -> VideoEncoderOp.delta_qp
//   replayer RGB -> RgbToNv12Op --------------------------------------> VideoEncoderOp.frame
//   VideoEncoderOp.packets -> EncodedStreamWriterOp

#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/managed_shutdown_signals.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "common/output/policy_sink.hpp"
#include "common/run_progress.hpp"
#include "common/video_source/video_stream_replayer.hpp"
#include "use_cases/use_case.hpp"
#if CAE_ENABLE_ENCODE
#include "common/encoding_pipeline/encoding_tail.hpp"
#endif

namespace {
namespace cae = context_aware_encoding;

// Every use case the application offers. Add a new one here and under use_cases/ (see the steps in
// use_cases/use_case.hpp).
struct UseCaseEntry {
  std::string_view name;
  std::unique_ptr<cae::UseCase> (*make)();
};
constexpr auto kUseCases = std::to_array<UseCaseEntry>({
    {"endoscopy", &cae::make_endoscopy_use_case},
    {"synthetic", &cae::make_synthetic_use_case},
});

// The application's own options. Every option, including a use case's, takes exactly one value.
constexpr auto kOptions = std::to_array<std::string_view>({
    "--use-case",
    "--data",
    "--basename",
    "--count",
    "--width",
    "--height",
    "--period-ms",
    "--timeout-seconds",
    "--synthetic",
    "--repeat",
    "--cae",
    "--cae-policy-config",
    "--cae-policy-dump",
    "--cae-codec",
    "--cae-qp",
    "--cae-output",
    "--cae-nv12-dump",
});

// Largest frame: the replayer's output pool and the endoscopy model are sized for it.
constexpr std::uint32_t kMaxWidth = 854U;
constexpr std::uint32_t kMaxHeight = 480U;
// Smallest frame NVENC encodes, measured on Jetson Thor; smaller frames fail at encoder start.
struct FrameSize {
  std::uint32_t width;
  std::uint32_t height;
};
constexpr FrameSize kMinH264Frame{145U, 49U};
constexpr FrameSize kMinHevcFrame{129U, 33U};
constexpr std::uint32_t kMaxTimeoutSeconds = 86400U;  // one day
// How often the stall check looks at the run's progress.
constexpr std::chrono::milliseconds kProgressPoll{100};

std::string use_case_names() {
  std::string names;
  for (const auto& entry : kUseCases)
    names += (names.empty() ? "" : ", ") + std::string(entry.name);
  return names;
}

enum class CaeMode { Policy, Encode };
struct Options {
  cae::VideoStreamReplayerParams replay;
  std::unique_ptr<cae::UseCase> use_case;
  std::string_view use_case_entry;  // kUseCases name of use_case
  bool help{false};
  std::uint32_t timeout_seconds{300U};  // stall allowance
  // The first option given that --synthetic true makes ineffective (--basename or --repeat).
  std::string_view ignored_by_synthetic;
  CaeMode cae{CaeMode::Policy};
  std::string cae_policy_config;  // empty: the use case's defaults (its config.json)
  std::string cae_policy_dump;
  // --cae encode only.
  bool cae_hevc{true};
  bool cae_encode_settings{false};  // --cae-codec or --cae-qp given
  std::uint32_t cae_qp{28U};        // constant QP of every block whose delta is 0
  std::string cae_output;
  std::string cae_nv12_dump;
};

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

bool is_help(std::string_view argument) { return argument == "-h" || argument == "--help"; }

// Whether option is one of the application's options or of the selected use case. A fresh
// instance answers for the use case, so the probe leaves the selected one untouched.
bool is_known_option(std::string_view option, const Options& opts) {
  if (std::ranges::find(kOptions, option) != kOptions.end()) return true;
  for (const auto& entry : kUseCases) {
    if (entry.name == opts.use_case_entry) return entry.make()->parse_option(option, "x");
  }
  return false;
}

Options parse_args(int argc, char** argv) {
  Options opts;
  if (const char* data = std::getenv("HOLOSCAN_INPUT_PATH"); data && *data) {
    opts.replay.directory = data;
  } else {
    opts.replay.directory = "data/endoscopy";
  }
  // Option positions: the first argument and the one after each option's value. An argument there
  // that does not start with '-' is a stray argument; it takes no value, so the next argument is
  // in an option position too, and the second pass reports it. Help is recognized only in an option
  // position, never as an option's value, and wins over every error. The use case is found first,
  // so its own options can be recognized wherever they appear.
  int use_case_options = 0;
  const char* use_case = nullptr;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument{argv[i]};
    if (is_help(argument)) {
      opts.help = true;
    } else if (argument.starts_with('-')) {
      if (argument == "--use-case") {
        ++use_case_options;
        if (i + 1 < argc) use_case = argv[i + 1];
      }
      ++i;  // the option's value
    }
  }
  if (opts.help) return opts;
  if (use_case_options > 1) throw std::invalid_argument("--use-case given more than once");
  if (use_case_options == 1) {
    if (use_case == nullptr) throw std::invalid_argument("missing value for --use-case");
    for (const auto& entry : kUseCases) {
      if (entry.name == use_case) {
        opts.use_case = entry.make();
        opts.use_case_entry = entry.name;
      }
    }
    if (!opts.use_case) {
      throw std::invalid_argument("--use-case requires one of " + use_case_names());
    }
  }

  std::set<std::string_view> given;
  for (int i = 1; i < argc; ++i) {
    const std::string_view option{argv[i]};
    if (!option.starts_with('-')) {
      throw std::invalid_argument("unknown option: " + std::string(option));
    }
    if (!given.insert(option).second) {
      throw std::invalid_argument(std::string(option) + " given more than once");
    }
    if (i + 1 >= argc) {
      if (is_known_option(option, opts)) {
        throw std::invalid_argument("missing value for " + std::string(option));
      }
      throw std::invalid_argument("unknown option: " + std::string(option));
    }
    const std::string_view value{argv[++i]};
    if (option == "--use-case") {
      continue;  // handled above
    } else if (option == "--data") {
      opts.replay.directory = value;
    } else if (option == "--basename") {
      opts.replay.basename = value;
      if (opts.ignored_by_synthetic.empty()) opts.ignored_by_synthetic = "--basename";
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
      if (opts.ignored_by_synthetic.empty()) opts.ignored_by_synthetic = "--repeat";
    } else if (option == "--cae") {
      if (value == "policy") {
        opts.cae = CaeMode::Policy;
      } else if (value == "encode") {
        opts.cae = CaeMode::Encode;
      } else {
        throw std::invalid_argument("--cae requires policy or encode");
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
    } else if (!opts.use_case || !opts.use_case->parse_option(option, value)) {
      throw std::invalid_argument("unknown option: " + std::string(option));
    }
  }
  return opts;
}

void usage(const char* argv0) {
  std::cout
      << "Usage: " << argv0
      << " --use-case NAME [options]\n"
         "Every option takes one value and may be given once.\n"
         "  --use-case NAME            Use case that generates the policy maps: "
      << use_case_names()
      << "\n"
         "  --cae policy|encode        policy (default) generates and checks one policy map per\n"
         "                             frame; encode also converts it to delta-QP and encodes\n"
         "                             every frame with it (needs a build with CAE_ENABLE_ENCODE)\n"
         "  --cae-policy-config FILE   Use-case policy configuration (default: the use case's\n"
         "                             built-in defaults, the same as its config.json)\n"
         "  --cae-policy-dump DIR      Write per-frame policy maps to a new directory\n"
         "  --cae-output FILE          encode: elementary stream to write (required); must not\n"
         "                             exist, in an existing writable directory\n"
         "  --cae-codec h264|hevc      encode: codec (default: hevc)\n"
         "  --cae-qp N                 encode: constant QP 0..51 before each block's delta\n"
         "                             (default: 28)\n"
         "  --cae-nv12-dump FILE       encode: also write every encoded picture as raw yuv420p;\n"
         "                             must not exist, in an existing writable directory\n"
         "  --data DIR                 Data directory with BASENAME.rgb and use-case files (or\n"
         "                             HOLOSCAN_INPUT_PATH; default: data/endoscopy)\n"
         "  --basename NAME            Input stream stem (default: surgical_video)\n"
         "  --count N                  Frames to process; 0 = whole video (default)\n"
         "  --repeat true|false        Repeat short video until count is reached (default: false)\n"
         "  --period-ms N              Replay period, 1..1000 ms (default: 33)\n"
         "  --timeout-seconds N        Stall allowance, 1..86400 s: the run fails when no policy\n"
         "                             map and no encoded access unit completes for N seconds,\n"
         "                             including the wait for the first one (default: 300)\n"
         "  --synthetic true|false     Deterministic test frames; requires a positive count and\n"
         "                             rejects --basename and --repeat\n"
         "  --width N --height N       RGB dimensions, at most 854x480 (default: 854x480); encode\n"
         "                             needs at least 145x49 (h264) or 129x33 (hevc)\n"
         "  -h, --help                 Print this help\n"
         "Use-case options:\n";
  for (const auto& entry : kUseCases) std::cout << entry.make()->usage();
}

// Whether path itself exists. symlink_status() does not follow a final symlink, so a dangling
// symlink exists. A missing path component or one that is not a directory means "does not exist";
// any other failure is reported.
bool path_exists(const std::filesystem::path& path) {
  std::error_code error;
  const auto status = std::filesystem::symlink_status(path, error);
  if (status.type() == std::filesystem::file_type::not_found) return false;
  if (error) {
    throw std::invalid_argument("cannot check " + path.string() + ": " + error.message());
  }
  return true;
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

// Whether path is directory or lies inside it; both are resolved.
bool is_within(const std::filesystem::path& path, const std::filesystem::path& directory) {
  return std::mismatch(directory.begin(), directory.end(), path.begin(), path.end()).first ==
         directory.end();
}

// An output file the application creates when the run starts: it must not exist yet, not even as
// a dangling symlink, and its directory must exist and be writable.
void require_new_output_file(const std::string& path, std::string_view option) {
  const std::string what = "cannot create " + std::string(option) + " file " + path + ": ";
  if (!std::filesystem::path(path).has_filename()) {
    throw std::invalid_argument(what + "the path names a directory");
  }
  if (path_exists(path)) throw std::invalid_argument("output already exists: " + path);
  std::error_code error;
  const auto parent = std::filesystem::absolute(path, error).parent_path();
  if (error) throw std::invalid_argument(what + error.message());
  const auto status = std::filesystem::status(parent, error);  // a symlink to a directory is fine
  if (status.type() == std::filesystem::file_type::not_found) {
    throw std::invalid_argument(what + "directory " + parent.string() + " does not exist");
  }
  if (error) throw std::invalid_argument(what + parent.string() + ": " + error.message());
  if (!std::filesystem::is_directory(status)) {
    throw std::invalid_argument(what + parent.string() + " is not a directory");
  }
  if (::access(parent.c_str(), W_OK | X_OK) != 0) {
    throw std::invalid_argument(what + "directory " + parent.string() + " is not writable");
  }
}

// The policy sink creates the dump directory when the run starts. Check now, without creating
// anything, that the closest existing ancestor is a directory this process can write to.
void require_creatable_directory(const std::filesystem::path& path) {
  std::filesystem::path ancestor = path.parent_path();
  while (!path_exists(ancestor) && ancestor.has_relative_path()) {
    ancestor = ancestor.parent_path();
  }
  std::error_code error;
  if (!std::filesystem::is_directory(ancestor, error) ||
      ::access(ancestor.c_str(), W_OK | X_OK) != 0) {
    throw std::invalid_argument("cannot create policy dump directory " + path.string() + ": " +
                                ancestor.string() + " is not a writable directory");
  }
}

// Every check uses non-throwing filesystem calls; anything the user must correct is reported as
// std::invalid_argument (exit status 2).
void validate(Options& opts) {
  // Option combinations need no files, so report them before any data check.
  if (!opts.use_case) {
    throw std::invalid_argument("--use-case is required: one of " + use_case_names());
  }
#if !CAE_ENABLE_ENCODE
  if (opts.cae == CaeMode::Encode) {
    throw std::invalid_argument(
        "--cae encode requires holoscan-multimedia Delta-QP encoding, which is not available in "
        "this build; use --cae policy");
  }
#endif
  const bool encode = opts.cae == CaeMode::Encode;
  if (!encode &&
      (!opts.cae_output.empty() || !opts.cae_nv12_dump.empty() || opts.cae_encode_settings)) {
    throw std::invalid_argument(
        "--cae-output, --cae-nv12-dump, --cae-codec and --cae-qp require --cae encode");
  }
  auto& p = opts.replay;
  if (!p.width || p.width > kMaxWidth || !p.height || p.height > kMaxHeight) {
    throw std::invalid_argument("--width must be 1..854 and --height must be 1..480");
  }
  if (encode) {
    const FrameSize minimum = opts.cae_hevc ? kMinHevcFrame : kMinH264Frame;
    if (p.width < minimum.width || p.height < minimum.height) {
      throw std::invalid_argument(std::string("--cae encode with ") +
                                  (opts.cae_hevc ? "hevc" : "h264") +
                                  " requires --width >= " + std::to_string(minimum.width) +
                                  " and --height >= " + std::to_string(minimum.height) +
                                  " (the smallest frame NVENC encodes)");
    }
  }
  if (!p.period_ms || p.period_ms > 1000) {
    throw std::invalid_argument("--period-ms must be 1..1000");
  }
  if (!opts.timeout_seconds || opts.timeout_seconds > kMaxTimeoutSeconds) {
    throw std::invalid_argument("--timeout-seconds must be 1..86400");
  }
  if (p.basename.empty() || p.basename == "." || p.basename == ".." ||
      std::filesystem::path(p.basename).filename() != p.basename) {
    throw std::invalid_argument("--basename must be a nonempty filename without directories");
  }
  if (p.synthetic && !opts.ignored_by_synthetic.empty()) {
    throw std::invalid_argument(std::string(opts.ignored_by_synthetic) +
                                " has no effect with --synthetic true");
  }
  if (encode) {
    if (opts.cae_output.empty()) throw std::invalid_argument("--cae encode requires --cae-output");
    require_new_output_file(opts.cae_output, "--cae-output");
    if (!opts.cae_nv12_dump.empty()) {
      require_new_output_file(opts.cae_nv12_dump, "--cae-nv12-dump");
      if (resolve_path(opts.cae_output) == resolve_path(opts.cae_nv12_dump)) {
        throw std::invalid_argument("--cae-output and --cae-nv12-dump name the same file: " +
                                    resolve_path(opts.cae_output).string());
      }
    }
  }
  if (p.synthetic) {
    if (!p.count) throw std::invalid_argument("--synthetic true requires --count > 0");
  } else {
    const auto path = std::filesystem::path(p.directory) / (p.basename + ".rgb");
    std::error_code error;
    const auto bytes = std::filesystem::file_size(path, error);
    const auto frame_bytes = std::uint64_t{p.width} * p.height * 3;
    if (error) {
      throw std::invalid_argument("cannot read RGB video " + path.string() + ": " +
                                  error.message());
    }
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
  opts.use_case->validate(
      cae::UseCaseSettings{.source = p, .policy_config = opts.cae_policy_config});
  if (!opts.cae_policy_dump.empty()) {
    // Resolved (see resolve_path) and without a trailing separator, so the checks below, every
    // message, the startup line and the sink all use the directory the path names.
    auto dump = resolve_path(opts.cae_policy_dump);
    if (!dump.has_filename()) dump = dump.parent_path();
    opts.cae_policy_dump = dump.string();
    if (path_exists(dump)) {
      throw std::invalid_argument("policy dump directory already exists: " + opts.cae_policy_dump);
    }
    require_creatable_directory(dump);
    // The sink creates the dump directory in start(), and no order is declared between that and
    // the start() calls that open the encoder's outputs. Depending on that order, an output that
    // is the dump directory or inside it would mix into the dump, fail to open, or make the sink
    // find its directory existing; rejecting such an output here makes the order irrelevant.
    for (const auto& [path, option] : {std::pair{&opts.cae_output, "--cae-output"},
                                       std::pair{&opts.cae_nv12_dump, "--cae-nv12-dump"}}) {
      if (!path->empty() && is_within(resolve_path(*path), dump)) {
        throw std::invalid_argument(
            std::string(option) + " " + *path +
            " must not be the --cae-policy-dump directory or inside it: " + opts.cae_policy_dump);
      }
    }
  }
}

int execute(const Options& opts) {
  // Establish signal ownership before TensorRT/CUDA create participant threads.
  auto signals = holoscan::ManagedShutdownSignals::create();
  if (!signals) throw std::runtime_error(signals.error().message);
  const bool encode = opts.cae == CaeMode::Encode;
  const std::string_view use_case = opts.use_case->name();
  auto progress = std::make_shared<cae::RunProgress>();
  progress->expected = opts.replay.count;
  progress->encode = encode;

  holoscan::Graph graph{"context-aware-encoding"};
  auto source = graph.op<cae::VideoStreamReplayerOp>("replayer");
  source.set_params(opts.replay);
  const cae::UseCaseSettings settings{.source = opts.replay,
                                      .policy_config = opts.cae_policy_config};
  cae::PolicyBranch branch = opts.use_case->build(graph, source->output, settings);
  if (branch.policy == nullptr) {
    throw std::logic_error("use case " + std::string(use_case) +
                           " returned no policy output from build()");
  }
  auto policy_sink = graph.op<cae::CaePolicySinkOp>(
      "cae_policy_sink", progress, std::string(use_case), branch.description, opts.cae_policy_dump,
      opts.replay.width, opts.replay.height);
  graph.add_flow(*branch.policy, policy_sink->policy,
                 holoscan::ConnectionOptions{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 2U});
  std::cout << "context_aware_encoding: use_case=" << use_case
            << " cae=" << (encode ? "encode " : "policy ") << branch.summary;
  if (!opts.cae_policy_dump.empty()) std::cout << " dump=" << opts.cae_policy_dump;
  std::cout << '\n';
  auto device_outputs = branch.device_outputs;
#if CAE_ENABLE_ENCODE
  if (encode) {
    const auto encode_outputs =
        cae::add_encoding_tail(graph, source->output, *branch.policy,
                               cae::EncodeSettings{.width = opts.replay.width,
                                                   .height = opts.replay.height,
                                                   .hevc = opts.cae_hevc,
                                                   .qp = opts.cae_qp,
                                                   .output = opts.cae_output,
                                                   .nv12_dump = opts.cae_nv12_dump},
                               progress);
    device_outputs.insert(device_outputs.end(), encode_outputs.begin(), encode_outputs.end());
    std::cout << "context_aware_encoding: cae=encode codec=" << (opts.cae_hevc ? "hevc" : "h264")
              << " qp=" << opts.cae_qp << " output=" << opts.cae_output << '\n';
  }
#endif

  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  holoscan::CompileOptions compile_options;
  for (const auto& [op, port] : device_outputs) {
    compile_options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
        .operator_path = op, .output_port = port, .device = holoscan::DeviceId{0}});
  }
  const auto plan = holoscan::compile(graph, std::move(compile_options));
  // Every compile diagnostic, once, with its severity and location; warnings such as
  // PORT_CONTRACT_RELAXED name the connection they concern.
  if (!plan.diagnostics().empty()) {
    std::cerr << "context_aware_encoding: compile diagnostics:\n"
              << holoscan::format_diagnostics(plan.diagnostics(), plan.graph()) << '\n';
  }
  if (!plan.ok()) {
    if (const char* debug = std::getenv("CAE_DEBUG_PLAN"); debug && *debug) {
      std::cerr << plan.json() << '\n';
    }
    return 1;
  }

  // --timeout-seconds bounds the time without progress, not the run: the run fails once no policy
  // map and no access unit has completed for that long, including before the first one (which may
  // wait for a TensorRT engine build).
  auto session = holoscan::run_async(plan, *signals);
  const std::chrono::seconds allowance{opts.timeout_seconds};
  std::uint64_t completed = progress->completed();
  auto last_progress = std::chrono::steady_clock::now();
  bool stalled = false;
  while (!session.wait_for(kProgressPoll)) {
    const auto now = std::chrono::steady_clock::now();
    if (const std::uint64_t current = progress->completed(); current != completed) {
      completed = current;
      last_progress = now;
    } else if (now - last_progress >= allowance) {
      stalled = true;
      break;
    }
  }
  if (stalled) {
    std::cerr << "pipeline stalled: no policy map or encoded access unit completed in "
              << opts.timeout_seconds << " s (--timeout-seconds); stopping\n";
    session.request_stop();
  }
  session.wait();
  const auto diagnostics = session.diagnostics();
  if (!diagnostics.empty()) {
    std::cerr << "context_aware_encoding: run diagnostics:\n"
              << holoscan::format_diagnostics(diagnostics, plan.graph()) << '\n';
  }
  // Warnings preserve evidence without failing the run; only errors do.
  const bool run_errors = std::ranges::any_of(diagnostics, [](const holoscan::Diagnostic& d) {
    return d.severity == holoscan::DiagnosticSeverity::kError;
  });
  const bool passed = !stalled && !run_errors &&
                      session.termination() == holoscan::RunTermination::kRequestedCompleted &&
                      progress->policies == opts.replay.count &&
                      (!encode || progress->encoded == opts.replay.count);
  std::cout << "context_aware_encoding: use_case=" << use_case << " expected=" << opts.replay.count
            << '\n';
  std::cout << "context_aware_encoding: cae=" << (encode ? "encode" : "policy")
            << " policies=" << progress->policies.load();
  if (encode) std::cout << " encoded=" << progress->encoded.load();
  std::cout << " verdict=" << (passed ? "PASS" : "FAIL") << '\n';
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
