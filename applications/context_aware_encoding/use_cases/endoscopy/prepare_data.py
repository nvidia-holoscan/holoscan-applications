#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare bounded sample data for the endoscopy use case of context-aware encoding."""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

RESOURCE_URL = (
    "https://api.ngc.nvidia.com/v2/resources/nvidia/clara-holoscan/"
    "holoscan_endoscopy_sample_data/versions/20230222/zip"
)
# SHA-256 of the archive served at RESOURCE_URL. A download is verified against it before
# anything is extracted; --archive files are the user's own and are not checked.
ARCHIVE_SHA256 = "768028e770390838e0e750c13e6611e1dc73a88c278039b1464e23586127f627"
# Bounds for the download: per-operation socket timeout and total size.
DOWNLOAD_TIMEOUT_SECONDS = 60
MAX_ARCHIVE_BYTES = 4 * 1024**3
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
MODEL_NAME = "tool_loc_convlstm.onnx"
SOURCE_VIDEO_NAME = "surgical_video.264"
OUTPUT_VIDEO_NAME = "surgical_video.rgb"
FRAME_BYTES = 854 * 480 * 3
DEFAULT_FRAMES = 300
REQUIRED_DECODER = "h264"
REQUIRED_FILTER = "scale"


class PreparationError(RuntimeError):
    """A user-facing sample-data preparation failure."""


def non_negative_integer(value: str) -> int:
    """Parse a non-negative integer for argparse."""
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    """Build and parse the command-line interface."""
    parser = argparse.ArgumentParser(
        description=(
            "Download or read the Holoscan endoscopy sample archive and prepare "
            "the model plus a contiguous 854x480 RGB24 video stream."
        )
    )
    parser.add_argument("--output", type=Path, required=True, help="destination directory")
    parser.add_argument(
        "--archive",
        type=Path,
        help=(
            "use a predownloaded NGC ZIP instead of downloading it; the file is treated as "
            "the user's own and is not checked against the pinned SHA-256 of the download"
        ),
    )
    parser.add_argument(
        "--frames",
        type=non_negative_integer,
        default=DEFAULT_FRAMES,
        metavar="N",
        help="maximum frames to convert (default: 300, about 10 seconds; 0 converts all)",
    )
    parser.add_argument(
        "--ffmpeg",
        default="ffmpeg",
        metavar="PATH",
        help="FFmpeg executable with the h264 decoder and libswscale (default: ffmpeg in PATH)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace existing prepared assets",
    )
    return parser.parse_args(arguments)


def valid_model(path: Path) -> bool:
    """Return whether path is a usable existing model asset."""
    return path.is_file() and path.stat().st_size > 0


def valid_rgb_video(path: Path) -> bool:
    """Return whether path contains one or more tightly packed RGB24 frames."""
    return (
        path.is_file()
        and path.stat().st_size >= FRAME_BYTES
        and path.stat().st_size % FRAME_BYTES == 0
    )


def safe_member_path(name: str) -> bool:
    """Accept relative POSIX ZIP paths without parent traversal."""
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts


def required_members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    """Locate exactly one safe regular member for each required basename."""
    matches: dict[str, list[zipfile.ZipInfo]] = {
        MODEL_NAME: [],
        SOURCE_VIDEO_NAME: [],
    }
    for member in archive.infolist():
        basename = PurePosixPath(member.filename).name
        if basename in matches and not member.is_dir():
            if not safe_member_path(member.filename):
                raise PreparationError(f"unsafe archive member path: {member.filename}")
            matches[basename].append(member)

    selected: dict[str, zipfile.ZipInfo] = {}
    for basename, candidates in matches.items():
        if not candidates:
            raise PreparationError(f"archive is missing {basename}")
        if len(candidates) != 1:
            raise PreparationError(f"archive contains duplicate {basename} members")
        selected[basename] = candidates[0]
    return selected


def extract_required_files(archive_path: Path, staging: Path) -> tuple[Path, Path]:
    """Copy only the required archive members into controlled staging paths."""
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = required_members(archive)
            model = staging / MODEL_NAME
            source_video = staging / SOURCE_VIDEO_NAME
            for basename, destination in (
                (MODEL_NAME, model),
                (SOURCE_VIDEO_NAME, source_video),
            ):
                with (
                    archive.open(members[basename]) as source,
                    destination.open("wb") as output,
                ):
                    shutil.copyfileobj(source, output)
    except zipfile.BadZipFile as error:
        raise PreparationError(f"invalid ZIP archive: {archive_path}") from error

    if model.stat().st_size == 0:
        raise PreparationError(f"archive member {MODEL_NAME} is empty")
    if source_video.stat().st_size == 0:
        raise PreparationError(f"archive member {SOURCE_VIDEO_NAME} is empty")
    return model, source_video


def describe_download_error(error: BaseException) -> str:
    """Describe a download failure by its cause, without any URL query string."""
    if isinstance(error, urllib.error.HTTPError):
        text = f"HTTP {error.code} {error.reason}"
    elif isinstance(error, urllib.error.URLError):
        reason = error.reason
        if isinstance(reason, BaseException):
            text = f"{type(reason).__name__}: {reason}"
        else:
            text = f"{type(error).__name__}: {reason}"
    else:
        text = f"{type(error).__name__}: {error}"
    # Redirects can lead to signed URLs, whose query strings are credentials.
    return re.sub(r"\?\S*", "?<query removed>", text)


def download_archive(destination: Path) -> None:
    """Download the pinned NGC resource to a staging path and verify its SHA-256."""
    digest = hashlib.sha256()
    received = 0
    try:
        with (
            urllib.request.urlopen(RESOURCE_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response,
            destination.open("wb") as output,
        ):
            length = response.headers.get("Content-Length")
            # ASCII digits only: str.isdigit() alone also accepts other Unicode digits, such as
            # superscript two (U+00B2), which int() rejects.
            if length and length.isascii() and length.isdigit() and int(length) > MAX_ARCHIVE_BYTES:
                raise PreparationError(
                    f"the NGC sample archive is larger than {MAX_ARCHIVE_BYTES} bytes"
                )
            while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
                received += len(chunk)
                if received > MAX_ARCHIVE_BYTES:
                    raise PreparationError(
                        f"the NGC sample archive is larger than {MAX_ARCHIVE_BYTES} bytes"
                    )
                digest.update(chunk)
                output.write(chunk)
    except PreparationError:
        raise
    except Exception as error:
        raise PreparationError(
            f"failed to download the NGC sample archive: {describe_download_error(error)}"
        ) from error
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise PreparationError(
            "the downloaded NGC sample archive does not match the pinned SHA-256 "
            f"(expected {ARCHIVE_SHA256}, got {digest.hexdigest()})"
        )


def ffmpeg_listing(ffmpeg: str, option: str) -> list[list[str]]:
    """Return the whitespace-separated fields of each line of an FFmpeg listing."""
    listing = subprocess.run(
        [ffmpeg, "-hide_banner", option],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if listing.returncode != 0:
        raise PreparationError(f"cannot read the {option} listing of {ffmpeg}")
    return [line.split() for line in listing.stdout.splitlines()]


def find_ffmpeg(executable: str) -> str:
    """Locate an FFmpeg executable that can decode H.264 and convert to RGB24."""
    ffmpeg = shutil.which(executable)
    if ffmpeg is None:
        raise PreparationError(f"FFmpeg executable was not found: {executable}")

    # The conversion needs the native H.264 decoder and the scale filter from
    # libswscale. Some builds, such as the Jetson (L4T) package, have neither
    # and then fail with an unrelated message after the download.
    missing = []
    decoders = {
        fields[1]
        for fields in ffmpeg_listing(ffmpeg, "-decoders")
        if len(fields) >= 2 and fields[0].startswith("V")
    }
    if REQUIRED_DECODER not in decoders:
        missing.append(f"the '{REQUIRED_DECODER}' decoder")
    filters = {
        fields[1]
        for fields in ffmpeg_listing(ffmpeg, "-filters")
        if len(fields) >= 3 and "->" in fields[2]
    }
    if REQUIRED_FILTER not in filters:
        missing.append(f"the '{REQUIRED_FILTER}' filter (libswscale)")
    if missing:
        raise PreparationError(
            f"{ffmpeg} does not have {' and '.join(missing)}. Install an FFmpeg build "
            f"that includes the native '{REQUIRED_DECODER}' decoder and libswscale, "
            "then put it first in PATH or select it with --ffmpeg"
        )
    return ffmpeg


def convert_video(ffmpeg: str, source: Path, destination: Path, frames: int) -> None:
    """Convert H.264 input to a contiguous, tightly packed RGB24 stream."""
    command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(source),
        "-an",
        "-vf",
        f"{REQUIRED_FILTER}=854:480",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
    ]
    if frames:
        command.extend(("-frames:v", str(frames)))
    command.append(str(destination))

    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise PreparationError(f"ffmpeg conversion failed with exit code {result.returncode}")
    if not valid_rgb_video(destination):
        raise PreparationError("ffmpeg produced an empty or incomplete RGB24 frame stream")
    if frames and destination.stat().st_size > frames * FRAME_BYTES:
        raise PreparationError("ffmpeg produced more frames than requested")


def install_assets(pairs: list[tuple[Path, Path]], staging: Path) -> None:
    """Move staged assets over their destinations, all or none.

    Each existing destination is first moved into staging (same directory tree, so every move is
    an atomic rename), then the staged asset takes its place. If a move fails, the assets already
    installed are removed and the previous ones are moved back, so a failure cannot leave a new
    model next to an old video. A previous asset that cannot be moved back is moved out of
    staging, which the caller deletes, to a "<name>.backup" path next to its destination, and a
    PreparationError names it. Limit: this is not atomic against the process being killed or
    the machine losing power between the renames; the previous assets then remain in the
    hidden .prepare-data-* directory in the output directory.
    """
    installed: list[tuple[Path, Path | None]] = []
    try:
        for staged, destination in pairs:
            backup = None
            if destination.exists() or destination.is_symlink():
                backup = staging / f"previous-{destination.name}"
                destination.replace(backup)
            installed.append((destination, backup))
            staged.replace(destination)
    except OSError as install_error:
        restored = True
        backups: list[Path] = []
        for destination, backup in reversed(installed):
            try:
                if backup is None:
                    destination.unlink(missing_ok=True)
                else:
                    backup.replace(destination)
            except OSError as error:
                print(
                    f"error: cannot restore {destination}: {error}",
                    file=sys.stderr,
                )
                restored = False
                if backup is not None:
                    backups.append(preserve_backup(backup, destination))
        if restored:
            raise
        kept = ", ".join(str(path) for path in backups) if backups else "none"
        raise PreparationError(
            f"installing the prepared assets failed ({install_error}) and the previous assets "
            f"could not be restored; backups of the previous assets: {kept}"
        ) from install_error


def preserve_backup(backup: Path, destination: Path) -> Path:
    """Move an unrestored backup out of staging, next to its destination; return where it is."""
    preserved = destination.with_name(f"{destination.name}.backup")
    suffix = 0
    while preserved.exists() or preserved.is_symlink():
        suffix += 1
        preserved = destination.with_name(f"{destination.name}.backup.{suffix}")
    try:
        backup.replace(preserved)
    except OSError as error:
        print(
            f"error: cannot preserve the previous {destination.name} at {preserved}: {error}; "
            f"it remains at {backup}, which is deleted on exit",
            file=sys.stderr,
        )
        return backup
    print(f"note: the previous {destination.name} is preserved at {preserved}", file=sys.stderr)
    return preserved


def note_kept_video(video: Path, frames: int) -> None:
    """Tell the user when a kept video may hold a different frame count than requested."""
    existing = video.stat().st_size // FRAME_BYTES
    if frames and existing == frames:
        return
    requested = "every frame (--frames 0)" if frames == 0 else f"--frames {frames}"
    print(
        f"note: kept the existing {video} with {existing} frames although {requested} was "
        "requested; pass --force to convert the video again"
    )


def prepare_data(options: argparse.Namespace) -> None:
    """Prepare the selected sample assets according to parsed options."""
    output = options.output
    model_destination = output / MODEL_NAME
    video_destination = output / OUTPUT_VIDEO_NAME

    model_is_valid = valid_model(model_destination)
    video_is_valid = valid_rgb_video(video_destination)
    if not options.force and model_is_valid and video_is_valid:
        print(f"Prepared assets already exist in {output}")
        note_kept_video(video_destination, options.frames)
        return

    if not options.force:
        invalid_existing = [
            path
            for path, valid in (
                (model_destination, model_is_valid),
                (video_destination, video_is_valid),
            )
            if path.exists() and not valid
        ]
        if invalid_existing:
            joined = ", ".join(str(path) for path in invalid_existing)
            raise PreparationError(
                f"refusing to replace invalid existing assets without --force: {joined}"
            )

    # Reject an unusable FFmpeg before the download.
    ffmpeg = find_ffmpeg(options.ffmpeg)

    output.mkdir(parents=True, exist_ok=True)
    if not output.is_dir():
        raise PreparationError(f"output is not a directory: {output}")

    with tempfile.TemporaryDirectory(prefix=".prepare-data-", dir=output) as temporary:
        staging = Path(temporary)
        archive_path = options.archive
        if archive_path is None:
            archive_path = staging / "sample.zip"
            download_archive(archive_path)
        elif not archive_path.is_file():
            raise PreparationError(f"archive does not exist: {archive_path}")

        staged_model, source_video = extract_required_files(archive_path, staging)
        staged_video = staging / OUTPUT_VIDEO_NAME
        convert_video(ffmpeg, source_video, staged_video, options.frames)

        replacements = []
        if options.force or not model_is_valid:
            replacements.append((staged_model, model_destination))
        if options.force or not video_is_valid:
            replacements.append((staged_video, video_destination))
        install_assets(replacements, staging)

    print(f"Prepared {model_destination} and {video_destination}")
    if not options.force and video_is_valid:
        note_kept_video(video_destination, options.frames)


def main(arguments: list[str] | None = None) -> int:
    """Run the command-line utility and convert expected errors to diagnostics."""
    options = parse_arguments(arguments)
    try:
        prepare_data(options)
    except (OSError, PreparationError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
