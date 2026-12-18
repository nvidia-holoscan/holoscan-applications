# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Annex B elementary stream checks shared by the encode tests (H.264 and HEVC).

Every NAL unit starts after a 00 00 01 start code (a four-byte 00 00 00 01 contains one).
Emulation prevention keeps that pattern out of NAL payloads, so a byte search finds every unit.
"""

# VideoEncoderOp's GOP: an IDR picture every 30 frames. A copy: kGopLength in
# common/encoding_pipeline/encoding_tail.cpp is the source of truth, and this must change with it.
GOP_LENGTH = 30

# NAL unit types. HEVC: VPS, SPS, PPS and the IDR slice types (IDR_W_RADL, IDR_N_LP); types below
# 32 are slices. H.264: SPS, PPS, and the IDR (5) and non-IDR (1) slice types.
HEVC_PARAMETER_SETS = (32, 33, 34)
HEVC_IDR = (19, 20)
H264_PARAMETER_SETS = (7, 8)
H264_IDR = (5,)
H264_SLICES = (1, 5)


def nal_units(stream):
    """Offset of the first header byte of every NAL unit, in stream order."""
    offsets = []
    i = stream.find(b"\x00\x00\x01")
    while 0 <= i and i + 3 < len(stream):
        offsets.append(i + 3)
        i = stream.find(b"\x00\x00\x01", i + 3)
    return offsets


def nal_type(stream, offset, hevc):
    """NAL unit type from the header at offset."""
    return (stream[offset] >> 1) & 0x3F if hevc else stream[offset] & 0x1F


def nal_types(stream, hevc):
    """NAL unit types in stream order."""
    return [nal_type(stream, offset, hevc) for offset in nal_units(stream)]


def picture_types(stream, hevc):
    """NAL type of the first slice of every coded picture, in stream order.

    A slice starts a picture when its first_slice_segment_in_pic_flag is set (HEVC: the first bit
    after the two-byte NAL header) or its first_mb_in_slice is 0 (H.264: the Exp-Golomb code "1",
    the first bit after the one-byte NAL header).
    """
    pictures = []
    for offset in nal_units(stream):
        kind = nal_type(stream, offset, hevc)
        header = 2 if hevc else 1
        if offset + header >= len(stream):
            continue
        is_slice = kind < 32 if hevc else kind in H264_SLICES
        if is_slice and stream[offset + header] & 0x80:
            pictures.append(kind)
    return pictures


def check_stream(stream, hevc, frames):
    """Check an encoded run of `frames` frames, no more than one GOP; raise AssertionError.

    The stream must start with a start code, carry its parameter sets in order (VPS, SPS, PPS for
    HEVC; SPS, PPS for H.264) before the first IDR slice, and hold exactly `frames` coded pictures:
    an IDR picture first and no other. Returns the picture types.
    """
    if frames > GOP_LENGTH:
        raise AssertionError(f"{frames} frames span more than one GOP of {GOP_LENGTH}")
    codec = "HEVC" if hevc else "H.264"
    if not stream.startswith((b"\x00\x00\x00\x01", b"\x00\x00\x01")):
        raise AssertionError(f"{codec} stream does not start with a start code: {stream[:8]!r}")
    types = nal_types(stream, hevc)
    idr = HEVC_IDR if hevc else H264_IDR
    first_idr = next((index for index, kind in enumerate(types) if kind in idr), None)
    if first_idr is None:
        raise AssertionError(f"{codec} stream has no IDR slice; NAL types {types[:16]}")
    parameter_sets = HEVC_PARAMETER_SETS if hevc else H264_PARAMETER_SETS
    positions = [types.index(kind) if kind in types else None for kind in parameter_sets]
    if None in positions or positions != sorted(positions) or positions[-1] > first_idr:
        raise AssertionError(
            f"{codec} parameter sets {parameter_sets} are not all present, in this order, before "
            f"the first IDR slice; NAL types {types[: first_idr + 1]}"
        )
    pictures = picture_types(stream, hevc)
    if len(pictures) != frames:
        raise AssertionError(f"{codec}: {len(pictures)} coded pictures, expected {frames}")
    if pictures[0] not in idr or any(kind in idr for kind in pictures[1:]):
        raise AssertionError(f"{codec} picture NAL types {pictures}, expected one leading IDR")
    return pictures
