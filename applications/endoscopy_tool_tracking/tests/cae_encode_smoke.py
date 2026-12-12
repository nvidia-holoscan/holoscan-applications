# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run --cae encode on the real model: neutral and policy-driven HEVC, and H.264.

Checks per run: success lines with every frame converted to a policy and encoded, an elementary
stream that carries the codec's parameter sets and exactly one coded picture per frame, the first
an IDR picture and no other (the GOP is longer than the run), an encoder-input dump of the right
size, and one policy map per frame. Across the HEVC runs: identical encoder input, and a
policy run whose bitstream differs from, and is smaller than, the neutral run's.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

FRAMES = 30
WIDTH, HEIGHT = 854, 480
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


def nal_types(stream, hevc):
    """NAL unit types in order, from Annex B start codes."""
    types = []
    i = 0
    while True:
        i = stream.find(b"\x00\x00\x01", i)
        if i < 0 or i + 3 >= len(stream):
            return types
        header = stream[i + 3]
        types.append((header >> 1) & 0x3F if hevc else header & 0x1F)
        i += 3


def picture_types(stream, hevc):
    """NAL type of the first slice of every coded picture, in stream order.

    A slice starts a picture when its first_slice_segment_in_pic_flag is set (HEVC: the first bit
    after the two-byte NAL header) or its first_mb_in_slice is 0 (H.264: the Exp-Golomb code "1",
    the first bit after the one-byte NAL header).
    """
    pictures = []
    i = 0
    while True:
        i = stream.find(b"\x00\x00\x01", i)
        if i < 0 or i + 5 >= len(stream):
            return pictures
        if hevc:
            kind = (stream[i + 3] >> 1) & 0x3F
            if kind < 32 and stream[i + 5] & 0x80:
                pictures.append(kind)
        else:
            kind = stream[i + 3] & 0x1F
            if kind in (1, 5) and stream[i + 4] & 0x80:
                pictures.append(kind)
        i += 3


def run(args, cache, work, name, config, codec="hevc"):
    work.mkdir()
    config_path = work / "config.json"
    config_path.write_text(json.dumps(config))
    output = work / f"out.{codec}"
    nv12 = work / "input.yuv"
    completed = subprocess.run(
        [
            args.binary,
            "--data",
            args.data,
            "--count",
            str(FRAMES),
            "--display",
            "false",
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
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    log = completed.stdout + completed.stderr
    if completed.returncode:
        raise AssertionError(f"{name}: exit {completed.returncode}\n{log}")
    for line in (
        f"consumed={FRAMES} tracked={FRAMES} inference=on verdict=PASS",
        f"cae=encode policies={FRAMES} encoded={FRAMES} verdict=PASS",
        f"cae=encode codec={codec} qp=28",
    ):
        if line not in completed.stdout:
            raise AssertionError(f"{name}: missing '{line}'\n{log}")
    stream = output.read_bytes()
    types = nal_types(stream, codec == "hevc")
    # HEVC: VPS 32, SPS 33, PPS 34, then an IDR slice (19 or 20). H.264: SPS 7, PPS 8, IDR 5.
    head = [32, 33, 34] if codec == "hevc" else [7, 8]
    if any(t not in types[:8] for t in head):
        raise AssertionError(f"{name}: stream starts with NAL types {types[:8]}")
    pictures = picture_types(stream, codec == "hevc")
    idr = (19, 20) if codec == "hevc" else (5,)
    if len(pictures) != FRAMES:
        raise AssertionError(f"{name}: {len(pictures)} coded pictures, expected {FRAMES}")
    if pictures[0] not in idr or any(kind in idr for kind in pictures[1:]):
        raise AssertionError(f"{name}: picture NAL types {pictures}, expected one leading IDR")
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
    with tempfile.TemporaryDirectory(prefix="endoscopy-cae-encode-") as tmp:
        root = Path(tmp)
        cache = str(root / "engines")
        Path(cache).mkdir()
        neutral, neutral_input = run(args, cache, root / "neutral", "neutral", NEUTRAL)
        policy, policy_input = run(args, cache, root / "policy", "policy", PROTECT_TOOLS)
        run(args, cache, root / "h264", "h264", PROTECT_TOOLS, codec="h264")
        if neutral_input != policy_input:
            raise AssertionError("the two runs encoded different pictures")
        if neutral == policy:
            raise AssertionError("the policy changed nothing in the bitstream")
        if len(policy) >= len(neutral):
            raise AssertionError(
                f"deprioritizing the background did not save bits: {len(policy)} >= {len(neutral)}"
            )
    print(
        f"CAE encode passed: neutral {len(neutral)} bytes, policy {len(policy)} bytes "
        f"({100 * (1 - len(policy) / len(neutral)):.1f}% smaller), H.264 stream valid"
    )


if __name__ == "__main__":
    main()
