# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run --cae encode on the real model: neutral and policy-driven runs for HEVC and for H.264.

Checks per run: success lines with every frame converted to a policy and encoded, an elementary
stream whose parameter sets (VPS, SPS, PPS for HEVC; SPS, PPS for H.264) come in order before the
first IDR slice and which holds exactly one coded picture per frame, the first an IDR picture and
no other (the encoder's GOP is 30 frames, and FRAMES is 30, so the run is one GOP), an
encoder-input dump of the right size, and one policy map per frame. Per codec, across the two
runs: identical encoder input, and a policy run whose bitstream differs from, and is smaller than,
the neutral run's.
"""

import argparse
import ctypes
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# Exit status that CTest reports as a skip (SKIP_RETURN_CODE in tests/CMakeLists.txt).
SKIP_EXIT_CODE = 77


def load_bitstream():
    """The shared Annex B checks in tests/common/bitstream.py."""
    path = Path(__file__).resolve().parents[1] / "common" / "bitstream.py"
    spec = importlib.util.spec_from_file_location("bitstream", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bitstream = load_bitstream()

FRAMES = 30
# One GOP at most, so the first picture is the only IDR picture.
if FRAMES > bitstream.GOP_LENGTH:
    raise AssertionError(f"FRAMES {FRAMES} exceeds the GOP of {bitstream.GOP_LENGTH} frames")
WIDTH, HEIGHT = 854, 480
# The application reports a stall after STALL_SECONDS without progress, which includes a cold
# TensorRT engine build; the subprocess timeout, well above it, only catches a hung shutdown.
STALL_SECONDS = 240
SUBPROCESS_TIMEOUT_SECONDS = 300
NEUTRAL = {
    "schema_version": 1,
    "class_threshold": 0.5,
    "mask_threshold": 0.3,
    "background_policy": "neutral",
    "classes": {
        name: "neutral"
        for name in (
            "grasper",
            "bipolar",
            "hook",
            "scissors",
            "clipper",
            "irrigator",
            "specimen_bag",
        )
    },
}
# Every tool class protect (QP offset -4), the background deprioritize (+4).
PROTECT_TOOLS = {
    **NEUTRAL,
    "background_policy": "deprioritize",
    "classes": {name: "protect" for name in NEUTRAL["classes"]},
}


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


def text_of(output):
    """Captured output as text; TimeoutExpired can carry bytes even in text mode."""
    if output is None:
        return ""
    return output.decode(errors="replace") if isinstance(output, bytes) else output


def run(args, cache, work, name, config, codec):
    work.mkdir()
    config_path = work / "config.json"
    config_path.write_text(json.dumps(config))
    output = work / f"out.{codec}"
    nv12 = work / "input.yuv"
    command = [
        args.binary,
        "--use-case",
        "endoscopy",
        "--data",
        args.data,
        "--count",
        str(FRAMES),
        "--timeout-seconds",
        str(STALL_SECONDS),
        "--engine-cache",
        cache,
        "--cae",
        "encode",
        "--cae-codec",
        codec,
        "--cae-qp",
        "28",
        "--cae-policy-config",
        str(config_path),
        "--cae-policy-dump",
        str(work / "policy"),
        "--cae-output",
        str(output),
        "--cae-nv12-dump",
        str(nv12),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise AssertionError(
            f"{name}: did not finish in {SUBPROCESS_TIMEOUT_SECONDS} s\n"
            f"stdout:\n{text_of(error.stdout)}\nstderr:\n{text_of(error.stderr)}"
        ) from error
    log = completed.stdout + completed.stderr
    if completed.returncode:
        raise AssertionError(f"{name}: exit {completed.returncode}\n{log}")
    for line in (
        f"use_case=endoscopy expected={FRAMES}",
        f"cae=encode policies={FRAMES} encoded={FRAMES} verdict=PASS",
        f"cae=encode codec={codec} qp=28",
    ):
        if line not in completed.stdout:
            raise AssertionError(f"{name}: missing '{line}'\n{log}")
    stream = output.read_bytes()
    try:
        bitstream.check_stream(stream, codec == "hevc", FRAMES)
    except AssertionError as error:
        raise AssertionError(f"{name}: {error}") from error
    if nv12.stat().st_size != FRAMES * WIDTH * HEIGHT * 3 // 2:
        raise AssertionError(f"{name}: encoder-input dump is {nv12.stat().st_size} bytes")
    maps = sorted((work / "policy" / "policy").glob("*.pgm"))
    if len(maps) != FRAMES:
        raise AssertionError(f"{name}: {len(maps)} policy maps")
    return stream, nv12.read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--data", required=True)
    args = parser.parse_args()
    if not cuda_device_available():
        print("no CUDA device; skipped")
        sys.exit(SKIP_EXIT_CODE)
    if not nvenc_available():
        print("NVENC is unavailable (libnvidia-encode.so.1 cannot be loaded); skipped")
        sys.exit(SKIP_EXIT_CODE)
    summary = []
    with tempfile.TemporaryDirectory(prefix="endoscopy-cae-encode-") as tmp:
        root = Path(tmp)
        cache = str(root / "engines")
        Path(cache).mkdir()
        for codec in ("hevc", "h264"):
            neutral, neutral_input = run(
                args, cache, root / f"{codec}-neutral", f"{codec} neutral", NEUTRAL, codec
            )
            policy, policy_input = run(
                args, cache, root / f"{codec}-policy", f"{codec} policy", PROTECT_TOOLS, codec
            )
            if neutral_input != policy_input:
                raise AssertionError(f"{codec}: the two runs encoded different pictures")
            if neutral == policy:
                raise AssertionError(f"{codec}: the policy changed nothing in the bitstream")
            if len(policy) >= len(neutral):
                raise AssertionError(
                    f"{codec}: deprioritizing the background did not save bits: "
                    f"{len(policy)} >= {len(neutral)}"
                )
            summary.append(
                f"{codec} neutral {len(neutral)} bytes, policy {len(policy)} bytes "
                f"({100 * (1 - len(policy) / len(neutral)):.1f}% smaller)"
            )
    print("CAE encode passed: " + "; ".join(summary))


if __name__ == "__main__":
    main()
