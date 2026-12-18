# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Application tests that need no model or data: the command line, validation, and complete runs
of the synthetic use case. CTest supplies CAE_EXECUTABLE and CAE_ENCODE; without CAE_EXECUTABLE
every test fails rather than skips. Without a CUDA device the suite exits 77, which CTest reports
as skipped; without NVENC only the runs that encode are skipped."""

import ctypes
import itertools
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import bitstream

EXECUTABLE = os.environ.get("CAE_EXECUTABLE", "")
# CTest sets this to 1 when the application is built with CAE_ENABLE_ENCODE.
CAE_ENCODE = os.environ.get("CAE_ENCODE") == "1"
# Exit status that CTest reports as a skip (SKIP_RETURN_CODE in tests/CMakeLists.txt).
SKIP_EXIT_CODE = 77


def cuda_device_available():
    """Whether the CUDA driver loads and reports a device (cuInit, then cuDeviceGetCount)."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    count = ctypes.c_int(0)
    return (
        cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    )


def nvenc_available():
    """Whether the driver's NVENC library loads; VideoEncoderOp opens the same library."""
    try:
        ctypes.CDLL("libnvidia-encode.so.1")
    except OSError:
        return False
    return True


# Runs that encode need NVENC; the command-line checks of --cae encode do not.
NVENC_AVAILABLE = nvenc_available()
NVENC_UNAVAILABLE = "NVENC is unavailable (libnvidia-encode.so.1 cannot be loaded)"

# Every run is bounded twice: by the application's stall allowance (--timeout-seconds) and, well
# above it, by the subprocess timeout, which only a run that cannot shut down reaches.
STALL_SECONDS = 30
SUBPROCESS_TIMEOUT_SECONDS = 120

# Defaults of the synthetic use case, read from use_cases/synthetic/config.json: the runs here use
# the built-in defaults (SyntheticPolicyConfig), which cae_policy_config_test keeps equal to it.
SYNTHETIC_CONFIG = json.loads(
    (pathlib.Path(__file__).resolve().parents[2] / "use_cases/synthetic/config.json").read_text()
)
SYNTHETIC_GRID = (SYNTHETIC_CONFIG["grid_width"], SYNTHETIC_CONFIG["grid_height"])
SYNTHETIC_BAND = SYNTHETIC_CONFIG["band_width"]

# The application's own options (kOptions in main.cpp), each with a value that parses, and the
# endoscopy use case's options.
APPLICATION_OPTIONS = {
    "--data": "data",
    "--basename": "video",
    "--count": "1",
    "--width": "64",
    "--height": "48",
    "--period-ms": "5",
    "--timeout-seconds": "10",
    "--synthetic": "true",
    "--repeat": "false",
    "--cae": "policy",
    "--cae-policy-config": "config.json",
    "--cae-policy-dump": "dump",
    "--cae-codec": "h264",
    "--cae-qp": "28",
    "--cae-output": "out.h264",
    "--cae-nv12-dump": "input.yuv",
}
ENDOSCOPY_OPTIONS = {"--model": "model.onnx", "--engine-cache": "engines"}

# Smallest frame NVENC encodes per codec. A copy: kMinH264Frame and kMinHevcFrame in main.cpp are
# the source of truth, and this must change with them.
MIN_FRAME = {"h264": (145, 49), "hevc": (129, 33)}


def synthetic_policy(row, column, band_width, frame_id):
    """The synthetic use case's policy of one cell (synthetic_policy() in C++)."""
    return ((row + column) // band_width + frame_id) % 5


def synthetic_rgb(width, height, frame_index):
    """The replayer's synthetic frame (fill_synthetic() in video_stream_replayer.hpp).

    Byte i of the interleaved RGB buffer is (i + 17 * frame_index) mod 256; then the first four
    bytes hold the 0-based frame_index, little endian.
    """
    data = bytearray((i + 17 * frame_index) & 0xFF for i in range(width * height * 3))
    data[:4] = frame_index.to_bytes(4, "little")
    return data


def bt709_i420(rgb, width, height):
    """Planar 4:2:0 (Y, U, V) of an RGB24 frame in BT.709 limited range, as RgbToNv12Op converts.

    Y = 16 + 219/255 * Y' with Y' = 0.2126 R + 0.7152 G + 0.0722 B; Cb = 128 + 224/255 * the mean
    of (B - Y')/1.8556 over the pixels of each 2x2 block, Cr the same with (R - Y')/1.5748; each
    rounded half up and clamped to 0..255.
    """

    def to_byte(value):
        return min(max(math.floor(value + 0.5), 0), 255)

    luma = bytearray(width * height)
    chroma_width, chroma_height = (width + 1) // 2, (height + 1) // 2
    blue = [0.0] * (chroma_width * chroma_height)
    red = [0.0] * (chroma_width * chroma_height)
    samples = [0] * (chroma_width * chroma_height)
    for y in range(height):
        for x in range(width):
            r, g, b = rgb[3 * (y * width + x) : 3 * (y * width + x) + 3]
            y_full = 0.2126 * r + 0.7152 * g + 0.0722 * b
            luma[y * width + x] = to_byte(16.0 + y_full * 219.0 / 255.0)
            block = (y // 2) * chroma_width + x // 2
            blue[block] += (b - y_full) / 1.8556
            red[block] += (r - y_full) / 1.5748
            samples[block] += 1
    u = bytes(to_byte(128.0 + s / n * 224.0 / 255.0) for s, n in zip(blue, samples, strict=True))
    v = bytes(to_byte(128.0 + s / n * 224.0 / 255.0) for s, n in zip(red, samples, strict=True))
    return bytes(luma), u, v


def text_of(output):
    """Captured output as text; TimeoutExpired can carry bytes even in text mode."""
    if output is None:
        return ""
    return output.decode(errors="replace") if isinstance(output, bytes) else output


class ApplicationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Fail, never skip, without the application: a suite that skips everything passes CTest.
        if not EXECUTABLE:
            raise RuntimeError("CAE_EXECUTABLE is not set; CTest sets it to the built application")
        if not os.access(EXECUTABLE, os.X_OK):
            raise RuntimeError(f"CAE_EXECUTABLE is not an executable file: {EXECUTABLE}")

    def run_app(self, *args, cwd=None, env=None, stall_seconds=STALL_SECONDS):
        """Run the application with args, after --timeout-seconds stall_seconds unless that is
        None. HOLOSCAN_INPUT_PATH is removed from the environment, then env is applied."""
        command = [EXECUTABLE]
        if stall_seconds is not None:
            command += ["--timeout-seconds", str(stall_seconds)]
        command += [str(arg) for arg in args]
        environment = {k: v for k, v in os.environ.items() if k != "HOLOSCAN_INPUT_PATH"}
        environment.update(env or {})
        try:
            return subprocess.run(
                command,
                text=True,
                capture_output=True,
                timeout=SUBPROCESS_TIMEOUT_SECONDS,
                check=False,
                cwd=cwd,
                env=environment,
            )
        except subprocess.TimeoutExpired as error:
            self.fail(
                f"{command} did not finish in {SUBPROCESS_TIMEOUT_SECONDS} s\n"
                f"stdout:\n{text_of(error.stdout)}\nstderr:\n{text_of(error.stderr)}"
            )

    def synthetic_run(self, *args, count=12, width=256, height=144, **kwargs):
        """A data-free run of the synthetic use case on synthetic frames."""
        return self.run_app(
            "--use-case", "synthetic", "--synthetic", "true", "--count", count,
            "--width", width, "--height", height, "--period-ms", "5", *args, **kwargs,
        )  # fmt: skip

    def assert_rejected(self, result, message):
        """Exit status 2 with message in the error output, before any run."""
        log = result.stdout + result.stderr
        self.assertEqual(result.returncode, 2, log)
        self.assertIn(message, result.stderr, log)
        self.assertNotIn("verdict=", result.stdout, log)
        self.assertNotIn("Usage:", result.stdout, log)

    def assert_help(self, result):
        log = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, log)
        self.assertTrue(result.stdout.startswith("Usage: "), log)
        self.assertNotIn("error:", result.stderr, log)

    def assert_passed(self, result, line):
        log = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, log)
        self.assertIn(line, result.stdout, log)

    def read_pgm(self, path):
        """Plain PGM: P2, width height, maxval, then the values row by row."""
        numbers = path.read_text().split()
        self.assertEqual(numbers[0], "P2")
        width, height, maxval = int(numbers[1]), int(numbers[2]), int(numbers[3])
        self.assertEqual(maxval, 4)
        values = [int(n) for n in numbers[4:]]
        self.assertEqual(len(values), width * height)
        return width, height, values

    # Command line -----------------------------------------------------------------------------

    def test_help_lists_the_use_cases(self):
        for option in ("--help", "-h"):
            with self.subTest(option=option):
                result = self.run_app(option)
                self.assert_help(result)
                for text in (
                    "--use-case",
                    "endoscopy",
                    "synthetic",
                    "--model",
                    "--cae policy|encode",
                    "-h, --help",
                    "Stall allowance, 1..86400 s",
                ):
                    self.assertIn(text, result.stdout)

    def test_help_wins_over_every_error(self):
        for args in (
            ("--use-case", "industrial", "--help"),
            ("--count", "bad", "-h"),
            ("stray", "-h"),
            ("--use-case", "synthetic", "--use-case", "synthetic", "-h"),
            ("--use-case", "synthetic", "--cae", "encode", "--width", "1", "--help"),
            ("-h", "--count"),
        ):
            with self.subTest(args=args):
                self.assert_help(self.run_app(*args, stall_seconds=None))

    def test_help_as_an_option_value_is_the_value(self):
        # Help is recognized only where an option is expected, never as an option's value.
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_app("--use-case", "synthetic", "--count", "-h", cwd=tmp)
            self.assert_rejected(result, "--count requires an unsigned 32-bit integer")
            result = self.synthetic_run("--cae-policy-config", "-h", count=1, cwd=tmp)
            self.assert_rejected(result, "cannot read synthetic policy config -h: ")
            result = self.run_app("--use-case", "--help", cwd=tmp)
            self.assert_rejected(result, "--use-case requires one of endoscopy, synthetic")

    def test_requires_a_known_use_case(self):
        result = self.run_app("--synthetic", "true", "--count", "1")
        self.assert_rejected(result, "--use-case is required: one of endoscopy, synthetic")
        result = self.run_app("--use-case", "industrial")
        self.assert_rejected(result, "--use-case requires one of endoscopy, synthetic")
        result = self.run_app("--use-case")
        self.assert_rejected(result, "missing value for --use-case")

    def test_every_option_may_be_given_once(self):
        cases = [("synthetic", "--use-case", "synthetic")]
        cases += [("synthetic", option, value) for option, value in APPLICATION_OPTIONS.items()]
        cases += [("endoscopy", option, value) for option, value in ENDOSCOPY_OPTIONS.items()]
        for use_case, option, value in cases:
            with self.subTest(option=option):
                args = ["--use-case", use_case]
                if option != "--use-case":
                    args += [option, value]
                result = self.run_app(*args, option, value, stall_seconds=None)
                self.assert_rejected(result, f"{option} given more than once")

    def test_rejects_a_stray_argument(self):
        for args, stray in (
            (("stray", "--use-case", "synthetic"), "stray"),
            (("--use-case", "synthetic", "stray", "--synthetic", "true", "--count", "1"), "stray"),
            (("--use-case", "synthetic", "--count", "1", "2"), "2"),
        ):
            with self.subTest(args=args):
                result = self.run_app(*args, stall_seconds=None)
                self.assert_rejected(result, f"unknown option: {stray}\n")

    def test_rejects_an_option_without_a_value(self):
        for use_case, option, message in (
            ("synthetic", "--count", "missing value for --count"),
            ("synthetic", "--cae-output", "missing value for --cae-output"),
            ("endoscopy", "--model", "missing value for --model"),
            # Another use case's option and an unknown option are unknown, not missing a value.
            ("synthetic", "--model", "unknown option: --model"),
            ("synthetic", "--bogus", "unknown option: --bogus"),
        ):
            with self.subTest(use_case=use_case, option=option):
                result = self.run_app("--use-case", use_case, option)
                self.assert_rejected(result, message)

    def test_use_case_options_belong_to_their_use_case(self):
        result = self.synthetic_run("--model", "x.onnx")
        self.assert_rejected(result, "unknown option: --model")

    def test_rejects_invalid_unsigned_options(self):
        for value in ("-1", "12bad", "4294967296", ""):
            with self.subTest(value=value):
                result = self.run_app("--use-case", "synthetic", "--count", value)
                self.assert_rejected(result, "--count requires an unsigned 32-bit integer")

    def test_rejects_invalid_booleans(self):
        for option in ("--synthetic", "--repeat"):
            with self.subTest(option=option):
                result = self.run_app("--use-case", "synthetic", option, "yes")
                self.assert_rejected(result, f"{option} requires true or false")

    def test_rejects_out_of_range_sizes_and_periods(self):
        size = "--width must be 1..854 and --height must be 1..480"
        for args, message in (
            (("--width", "855"), size),
            (("--width", "0"), size),
            (("--height", "481"), size),
            (("--height", "0"), size),
            (("--period-ms", "0"), "--period-ms must be 1..1000"),
            (("--period-ms", "1001"), "--period-ms must be 1..1000"),
        ):
            with self.subTest(args=args):
                result = self.run_app(
                    "--use-case", "synthetic", "--synthetic", "true", "--count", "1", *args
                )
                self.assert_rejected(result, message)

    def test_timeout_seconds_is_bounded(self):
        for value in ("0", "86401"):
            with self.subTest(value=value):
                result = self.synthetic_run("--timeout-seconds", value, stall_seconds=None)
                self.assert_rejected(result, "--timeout-seconds must be 1..86400")
        result = self.synthetic_run("--timeout-seconds", "86400", count=2, stall_seconds=None)
        self.assert_passed(result, "cae=policy policies=2 verdict=PASS")

    def test_basename_must_be_a_plain_filename(self):
        for value in ("../x", "a/b", ".", ".."):
            with self.subTest(value=value):
                result = self.run_app("--use-case", "synthetic", "--basename", value)
                self.assert_rejected(
                    result, "--basename must be a nonempty filename without directories"
                )

    def test_synthetic_frames_reject_file_options(self):
        for args, option in (
            (("--basename", "clip"), "--basename"),
            (("--repeat", "true"), "--repeat"),
            (("--repeat", "false"), "--repeat"),
            # The first of them is reported.
            (("--repeat", "true", "--basename", "clip"), "--repeat"),
        ):
            with self.subTest(args=args):
                result = self.synthetic_run(*args, count=1)
                self.assert_rejected(result, f"{option} has no effect with --synthetic true")

    def test_cae_rejects_unknown_mode(self):
        for mode in ("off", "fast"):
            with self.subTest(mode=mode):
                result = self.run_app("--use-case", "synthetic", "--cae", mode)
                self.assert_rejected(result, "--cae requires policy or encode")

    def test_cae_paths_must_not_be_empty(self):
        for option in ("--cae-policy-config", "--cae-policy-dump"):
            with self.subTest(option=option):
                result = self.run_app("--use-case", "synthetic", option, "")
                self.assert_rejected(result, f"{option} requires a path")

    def test_zero_synthetic_count_rejected(self):
        result = self.synthetic_run(count=0)
        self.assert_rejected(result, "--synthetic true requires --count > 0")

    # Source validation ------------------------------------------------------------------------

    def test_rejects_a_missing_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_app("--use-case", "synthetic", "--data", tmp)
            self.assert_rejected(result, f"cannot read RGB video {tmp}/surgical_video.rgb: ")
            result = self.run_app("--use-case", "synthetic", "--data", tmp, "--basename", "clip")
            self.assert_rejected(result, f"cannot read RGB video {tmp}/clip.rgb: ")

    def test_data_defaults_to_holoscan_input_path(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as other:
            args = ("--use-case", "synthetic", "--width", "8", "--height", "6", "--period-ms", "1")
            environment = {"HOLOSCAN_INPUT_PATH": tmp}
            result = self.run_app(*args, env=environment)
            self.assert_rejected(result, f"cannot read RGB video {tmp}/surgical_video.rgb: ")
            # --data overrides it.
            result = self.run_app(*args, "--data", other, env=environment)
            self.assert_rejected(result, f"cannot read RGB video {other}/surgical_video.rgb: ")
            (pathlib.Path(tmp) / "surgical_video.rgb").write_bytes(bytes(range(144)) * 2)
            result = self.run_app(*args, env=environment)
            self.assert_passed(result, "cae=policy policies=2 verdict=PASS")
            # Without HOLOSCAN_INPUT_PATH the default is data/endoscopy in the working directory.
            result = self.run_app(*args, cwd=other)
            self.assert_rejected(
                result, "cannot read RGB video data/endoscopy/surgical_video.rgb: "
            )

    def test_rejects_truncated_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "surgical_video.rgb").write_bytes(b"x" * 143)
            result = self.run_app(
                "--use-case", "synthetic", "--data", root, "--width", "8", "--height", "6"
            )
            self.assert_rejected(result, "RGB video must contain a positive whole number of frames")

    def test_count_exceeding_video_requires_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "surgical_video.rgb").write_bytes(bytes(range(144)))
            args = ("--use-case", "synthetic", "--data", root, "--width", "8", "--height", "6",
                    "--count", "3", "--period-ms", "1")  # fmt: skip
            result = self.run_app(*args)
            self.assert_rejected(result, "--count exceeds video length; use --repeat true to loop")
            result = self.run_app(*args, "--repeat", "true")
            self.assert_passed(result, "cae=policy policies=3 verdict=PASS")

    # Endoscopy use case validation (no model run) ------------------------------------------------

    def test_endoscopy_requires_the_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_app(
                "--use-case", "endoscopy", "--data", tmp, "--synthetic", "true", "--count", "1"
            )
            self.assert_rejected(result, f"model is missing: {tmp}/tool_loc_convlstm.onnx")
            self.assertIn("prepare_data.py", result.stderr)

    def test_endoscopy_requires_the_model_input_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "tool_loc_convlstm.onnx").write_bytes(b"model placeholder")
            result = self.run_app(
                "--use-case", "endoscopy", "--data", root, "--synthetic", "true",
                "--count", "1", "--width", "64", "--height", "48",
            )  # fmt: skip
            self.assert_rejected(result, "the endoscopy use case requires 854x480 RGB input")

    def test_policy_config_errors_fail_before_running(self):
        endoscopy = {
            "missing.json": (None, "cannot read CAE policy config {path}: "),
            "unknown_class.json": (
                '{"schema_version": 1, "classes": {"forceps": "protect"}}',
                (
                    'CAE policy config: unknown class "forceps"; use a class number 0..6 or one '
                    "of grasper, bipolar, hook, scissors, clipper, irrigator, specimen_bag"
                ),
            ),
            "bad_policy.json": (
                '{"schema_version": 1, "classes": {"hook": "boost"}}',
                (
                    "CAE policy config: classes.hook must be one of neutral, protect, "
                    "protect_strong, deprioritize, deprioritize_strong, or 0..4"
                ),
            ),
            "duplicate.json": (
                '{"schema_version": 1, "classes": {"0": "protect", "grasper": 1}}',
                "CAE policy config: class 0 (grasper) is assigned more than once",
            ),
            "threshold.json": (
                '{"schema_version": 1, "class_threshold": 2}',
                "CAE policy config: class_threshold must be a number in [0, 1]",
            ),
            "no_version.json": ("{}", "CAE policy config: schema_version is required"),
        }
        synthetic = {
            "missing.json": (None, "cannot read synthetic policy config {path}: "),
            "zero_grid.json": (
                '{"schema_version": 1, "grid_width": 0}',
                "synthetic policy config: grid_width must be an integer 1..1024",
            ),
            "classes.json": (
                '{"schema_version": 1, "classes": {}}',
                'synthetic policy config: unknown field "classes"',
            ),
            "version.json": (
                '{"schema_version": 2}',
                "synthetic policy config: schema_version must be 1",
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "tool_loc_convlstm.onnx").write_bytes(b"model placeholder")
            for use_case, configs in (("endoscopy", endoscopy), ("synthetic", synthetic)):
                for name, (text, message) in configs.items():
                    with self.subTest(use_case=use_case, config=name):
                        path = root / f"{use_case}_{name}"
                        if text is not None:
                            path.write_text(text)
                        result = self.run_app(
                            "--use-case", use_case, "--data", root, "--synthetic", "true",
                            "--count", "1", "--cae-policy-config", path,
                        )  # fmt: skip
                        self.assert_rejected(result, message.format(path=path))

    # Policy dump paths --------------------------------------------------------------------------

    def test_policy_dump_must_be_new(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp).resolve()
            result = self.synthetic_run("--cae-policy-dump", root)
            self.assert_rejected(result, f"policy dump directory already exists: {root}\n")
            # A dangling symlink exists as well.
            (root / "link").symlink_to(root / "missing")
            result = self.synthetic_run("--cae-policy-dump", root / "link")
            self.assert_rejected(result, f"policy dump directory already exists: {root / 'link'}")
            self.assertFalse((root / "missing").exists())

    def test_policy_dump_must_be_creatable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp).resolve()
            (root / "a_file").write_text("not a directory")
            dump = root / "a_file" / "dump"
            result = self.synthetic_run("--cae-policy-dump", dump)
            self.assert_rejected(
                result,
                f"cannot create policy dump directory {dump}: {root / 'a_file'} is not a "
                "writable directory",
            )
            self.assertFalse(dump.exists())

    def test_policy_dump_path_is_reported_absolute_and_normalized(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp).resolve()
            (root / "existing").mkdir()
            result = self.run_app(
                "--use-case", "synthetic", "--synthetic", "true", "--count", "1",
                "--cae-policy-dump", "sub/./../existing/", cwd=root,
            )  # fmt: skip
            self.assert_rejected(result, f"already exists: {root / 'existing'}\n")

    def test_policy_dump_follows_a_symlink_before_dot_dot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp).resolve()
            (root / "session" / "clips").mkdir(parents=True)
            (root / "session" / "policy").mkdir()
            (root / "current").symlink_to(root / "session" / "clips")
            # current/../policy is session/policy, which exists. Removing ".." from the text
            # instead would name root/policy, which does not.
            result = self.synthetic_run("--cae-policy-dump", root / "current" / ".." / "policy")
            self.assert_rejected(result, f"already exists: {root / 'session' / 'policy'}\n")
            self.assertFalse((root / "policy").exists())

    # Complete synthetic runs ------------------------------------------------------------------

    def test_synthetic_policy_run_dumps_every_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump = pathlib.Path(tmp) / "dump"
            result = self.synthetic_run("--cae-policy-dump", dump)
            self.assert_passed(result, "cae=policy policies=12 verdict=PASS")
            grid = f"grid={SYNTHETIC_GRID[0]}x{SYNTHETIC_GRID[1]} band_width={SYNTHETIC_BAND}"
            self.assertIn(f"use_case=synthetic cae=policy {grid}", result.stdout)
            manifest = json.loads((dump / "manifest.json").read_text())
            self.assertEqual(manifest["use_case"], "synthetic")
            self.assertEqual(manifest["map"]["width"], SYNTHETIC_GRID[0])
            self.assertEqual(manifest["map"]["height"], SYNTHETIC_GRID[1])
            self.assertEqual(manifest["config"]["band_width"], SYNTHETIC_BAND)
            frames = [json.loads(line) for line in (dump / "frames.jsonl").read_text().splitlines()]
            self.assertEqual([frame["frame_id"] for frame in frames], list(range(1, 13)))
            # The replayer stamps every frame with a capture time and the synthetic use case
            # forwards it, so every map has one, and they strictly increase.
            times = [frame["capture_timestamp_ns"] for frame in frames]
            self.assertTrue(all(type(time) is int for time in times), times)
            self.assertTrue(all(a < b for a, b in itertools.pairwise(times)), times)
            for frame in frames:
                width, height, values = self.read_pgm(dump / frame["file"])
                self.assertEqual((width, height), SYNTHETIC_GRID)
                expected = [
                    synthetic_policy(row, column, SYNTHETIC_BAND, frame["frame_id"])
                    for row in range(height)
                    for column in range(width)
                ]
                self.assertEqual(values, expected, f"frame {frame['frame_id']}")
                self.assertEqual(sum(frame["counts"].values()), width * height)
                self.assertTrue((dump / frame["view"]).read_bytes().startswith(b"\x89PNG"))

    def test_synthetic_policy_config_sets_the_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            config = root / "grid.json"
            config.write_text(
                '{"schema_version": 1, "grid_width": 8, "grid_height": 4, "band_width": 1}'
            )
            dump = root / "dump"
            result = self.synthetic_run(
                "--cae-policy-config", config, "--cae-policy-dump", dump, count=3
            )
            self.assert_passed(result, "cae=policy policies=3 verdict=PASS")
            width, height, values = self.read_pgm(dump / "policy" / "policy_000002.pgm")
            self.assertEqual((width, height), (8, 4))
            self.assertEqual(values[:8], [synthetic_policy(0, c, 1, 2) for c in range(8)])

    # --cae encode -------------------------------------------------------------------------------

    @unittest.skipIf(CAE_ENCODE, "this build includes --cae encode")
    def test_encode_rejected_until_multimedia_is_available(self):
        result = self.synthetic_run("--cae", "encode")
        self.assert_rejected(result, "--cae encode requires holoscan-multimedia Delta-QP encoding")

    def test_encode_options_require_encode_mode(self):
        for option, value in (
            ("--cae-output", "x"),
            ("--cae-nv12-dump", "x"),
            ("--cae-codec", "h264"),
            ("--cae-qp", "30"),
        ):
            with self.subTest(option=option):
                result = self.synthetic_run(option, value)
                self.assert_rejected(
                    result,
                    "--cae-output, --cae-nv12-dump, --cae-codec and --cae-qp require --cae encode",
                )

    @unittest.skipUnless(CAE_ENCODE, "requires a build with --cae encode")
    def test_encode_requires_an_output(self):
        result = self.synthetic_run("--cae", "encode")
        self.assert_rejected(result, "--cae encode requires --cae-output")

    @unittest.skipUnless(CAE_ENCODE, "requires a build with --cae encode")
    def test_encode_option_values_are_checked(self):
        for args, message in (
            (("--cae-codec", "av1"), "--cae-codec requires h264 or hevc"),
            (("--cae-qp", "52"), "--cae-qp must be 0..51"),
            (("--cae-output", ""), "--cae-output requires a path"),
            (("--cae-nv12-dump", ""), "--cae-nv12-dump requires a path"),
        ):
            with self.subTest(args=args):
                result = self.synthetic_run("--cae", "encode", *args)
                self.assert_rejected(result, message)

    @unittest.skipUnless(CAE_ENCODE, "requires a build with --cae encode")
    def test_encode_requires_the_minimum_frame_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for codec, (width, height) in MIN_FRAME.items():
                for size in ((width - 1, height), (width, height - 1), (width, height)):
                    with self.subTest(codec=codec, size=size):
                        # Only the run at the minimum encodes; skipTest() skips just this subtest.
                        if size == (width, height) and not NVENC_AVAILABLE:
                            self.skipTest(NVENC_UNAVAILABLE)
                        output = root / f"out_{size[0]}x{size[1]}.{codec}"
                        result = self.synthetic_run(
                            "--cae", "encode", "--cae-codec", codec, "--cae-output", output,
                            count=3, width=size[0], height=size[1],
                        )  # fmt: skip
                        if size != (width, height):
                            self.assert_rejected(
                                result,
                                f"--cae encode with {codec} requires --width >= {width} and "
                                f"--height >= {height} (the smallest frame NVENC encodes)",
                            )
                            self.assertFalse(output.exists())
                        else:
                            self.assert_passed(
                                result, "cae=encode policies=3 encoded=3 verdict=PASS"
                            )
                            bitstream.check_stream(output.read_bytes(), codec == "hevc", 3)

    @unittest.skipUnless(CAE_ENCODE, "requires a build with --cae encode")
    def test_encode_never_overwrites_an_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp).resolve()
            existing = root / "existing"
            existing.write_bytes(b"keep")
            # A dangling symlink is an existing output too: writing would create its target.
            dangling = root / "dangling"
            dangling.symlink_to(root / "target")
            for path in (existing, dangling):
                for option in ("--cae-output", "--cae-nv12-dump"):
                    with self.subTest(path=path.name, option=option):
                        args = ["--cae", "encode"]
                        if option == "--cae-nv12-dump":
                            args += ["--cae-output", root / "out.hevc"]
                        result = self.synthetic_run(*args, option, path)
                        self.assert_rejected(result, f"output already exists: {path}\n")
            self.assertEqual(existing.read_bytes(), b"keep")
            self.assertFalse((root / "target").exists())
            self.assertFalse((root / "out.hevc").exists())

    @unittest.skipUnless(CAE_ENCODE, "requires a build with --cae encode")
    def test_encode_outputs_need_a_writable_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp).resolve()
            (root / "a_file").write_text("not a directory")
            cases = [
                (f"{root}/missing/out.hevc", f"directory {root}/missing does not exist"),
                (f"{root}/a_file/out.hevc", f"{root}/a_file is not a directory"),
                (f"{root}/new/", "the path names a directory"),
            ]
            read_only = root / "read_only"
            if os.geteuid() != 0:  # root may write to any directory
                read_only.mkdir(mode=0o555)
                cases.append((f"{read_only}/out.hevc", f"directory {read_only} is not writable"))
            try:
                for path, reason in cases:
                    for option in ("--cae-output", "--cae-nv12-dump"):
                        with self.subTest(path=path, option=option):
                            args = ["--cae", "encode"]
                            if option == "--cae-nv12-dump":
                                args += ["--cae-output", root / "out.hevc"]
                            result = self.synthetic_run(*args, option, path)
                            self.assert_rejected(
                                result, f"cannot create {option} file {path}: {reason}"
                            )
            finally:
                # Restore write permission inside the temporary directory's lifetime, so its
                # cleanup can remove the directory.
                if read_only.exists():
                    read_only.chmod(0o755)
            self.assertFalse((root / "out.hevc").exists())

    @unittest.skipUnless(CAE_ENCODE, "requires a build with --cae encode")
    def test_encode_outputs_must_not_be_the_policy_dump(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp).resolve()
            dump = root / "dump"
            for option in ("--cae-output", "--cae-nv12-dump"):
                with self.subTest(option=option):
                    args = ["--cae", "encode", "--cae-policy-dump", dump]
                    if option == "--cae-nv12-dump":
                        args += ["--cae-output", root / "out.hevc"]
                    result = self.synthetic_run(*args, option, dump)
                    self.assert_rejected(
                        result,
                        f"{option} {dump} must not be the --cae-policy-dump directory or inside "
                        f"it: {dump}",
                    )
            self.assertFalse(dump.exists())
            self.assertFalse((root / "out.hevc").exists())

    @unittest.skipUnless(CAE_ENCODE, "requires a build with --cae encode")
    def test_encode_outputs_must_be_different_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp).resolve()
            (root / "dir").mkdir()
            (root / "link").symlink_to(root / "dir")
            output = root / "out.hevc"
            # The same file spelled three ways: as given, through "..", and through a symlink
            # whose ".." is its target's parent.
            for nv12 in (
                output,
                root / "dir" / ".." / "out.hevc",
                root / "link" / ".." / "out.hevc",
            ):
                with self.subTest(nv12=nv12):
                    result = self.synthetic_run(
                        "--cae", "encode", "--cae-output", output, "--cae-nv12-dump", nv12
                    )
                    self.assert_rejected(result, f"name the same file: {output}\n")
            self.assertFalse(output.exists())

    def encode_synthetic(self, root, codec, band_width):
        """Encode the 12 synthetic frames with a band_width; returns (stream, encoder input)."""
        name = f"{codec}_band{band_width}"
        config = root / f"{name}.json"
        config.write_text(json.dumps({"schema_version": 1, "band_width": band_width}))
        output = root / f"{name}.{codec}"
        nv12 = root / f"{name}.yuv"
        result = self.synthetic_run(
            "--cae", "encode", "--cae-codec", codec, "--cae-output", output,
            "--cae-nv12-dump", nv12, "--cae-policy-config", config,
        )  # fmt: skip
        self.assert_passed(result, "cae=encode policies=12 encoded=12 verdict=PASS")
        self.assertIn(f"cae=encode codec={codec} qp=28 output={output}\n", result.stdout)
        return output.read_bytes(), nv12.read_bytes()

    @unittest.skipUnless(CAE_ENCODE, "requires a build with --cae encode")
    @unittest.skipUnless(NVENC_AVAILABLE, NVENC_UNAVAILABLE)
    def test_synthetic_encode_writes_one_picture_per_frame(self):
        width, height, count = 256, 144, 12
        luma_bytes, chroma_bytes = width * height, (width // 2) * (height // 2)
        frame_bytes = luma_bytes + 2 * chroma_bytes
        expected = [
            bt709_i420(synthetic_rgb(width, height, i), width, height) for i in range(count)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for codec in ("hevc", "h264"):
                with self.subTest(codec=codec):
                    stream, nv12 = self.encode_synthetic(root, codec, SYNTHETIC_BAND)
                    # Twelve frames are less than one GOP: one IDR picture first, then no other.
                    bitstream.check_stream(stream, codec == "hevc", count)
                    self.assertEqual(len(nv12), count * frame_bytes)
                    # The encoder input is the replayer's frame in BT.709 limited range, to +-1.
                    for index in range(count):
                        frame = nv12[index * frame_bytes : (index + 1) * frame_bytes]
                        planes = (
                            frame[:luma_bytes],
                            frame[luma_bytes : luma_bytes + chroma_bytes],
                            frame[luma_bytes + chroma_bytes :],
                        )
                        for plane, got, want in zip("YUV", planes, expected[index], strict=True):
                            worst = max(abs(a - b) for a, b in zip(got, want, strict=True))
                            self.assertLessEqual(worst, 1, f"frame {index + 1}, plane {plane}")

    @unittest.skipUnless(CAE_ENCODE, "requires a build with --cae encode")
    @unittest.skipUnless(NVENC_AVAILABLE, NVENC_UNAVAILABLE)
    def test_synthetic_encode_follows_the_policy_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for codec in ("hevc", "h264"):
                with self.subTest(codec=codec):
                    narrow, narrow_input = self.encode_synthetic(root, codec, 1)
                    wide, wide_input = self.encode_synthetic(root, codec, 3)
                    bitstream.check_stream(narrow, codec == "hevc", 12)
                    bitstream.check_stream(wide, codec == "hevc", 12)
                    # The same pictures encoded with different maps give different streams.
                    self.assertEqual(narrow_input, wide_input, "the encoder inputs differ")
                    self.assertNotEqual(narrow, wide, "the policy map changed nothing")


if __name__ == "__main__":
    # A gpu test (tests/CMakeLists.txt): without a CUDA device the whole suite is skipped, since
    # its complete runs need one.
    if not cuda_device_available():
        print("no CUDA device; skipped")
        sys.exit(SKIP_EXIT_CODE)
    unittest.main()
