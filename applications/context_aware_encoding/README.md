# Context-Aware Encoding

This application encodes video with a quality that follows the content. A
selectable *use case* looks at every frame and produces a policy map: for each
region of the frame, whether to keep more quality or to spend fewer bits. A
shared pipeline converts the map to per-block QP offsets and encodes the frame
with them on NVENC. The application uses the typed ports and
compose/compile/run APIs of Holoscan SDK 5.1 or later.

```mermaid
flowchart LR
    R[RGB replay] --> U["Use case<br>(endoscopy, synthetic)"]
    U -->|"policy map<br>U8, values 0-4"| S["Policy sink:<br>validation, counts<br>and optional dumps"]
    U --> Q[PolicyMapToDeltaQpOp]
    R --> N[RgbToNv12Op]
    N --> E[VideoEncoderOp]
    Q -->|delta-QP grid| E
    E --> W[Encoded stream writer]
```

Two use cases are included:

| Use case | Policy source | Data |
| --- | --- | --- |
| `endoscopy` | The CAMMA tool-tracking ConvLSTM model. Detected tool classes and the background take the policies of a class-to-policy table. | Prepared endoscopy sample (model and RGB24 video) |
| `synthetic` | A deterministic diagonal band pattern that moves by one band every frame. | None; replays the sample video or synthetic frames |

The application has two modes. `--cae policy` (the default) generates and checks
one policy map per frame. `--cae encode` also encodes every frame with its map.

## Layout

| Path | Contents |
| --- | --- |
| `main.cpp` | Command line, graph assembly and completion |
| `common/video_source/` | RGB24 file and synthetic-frame replayer |
| `common/encoding_pipeline/` | `RgbToNv12Op` and the shared encode tail |
| `common/output/` | Policy sink, policy dumps and the encoded stream writer |
| `policy/` | The policy vocabulary and the JSON reader shared by use cases |
| `policy/inference_to_policy/` | `InferenceToPolicyOp`: model probabilities and masks to a policy map |
| `use_cases/use_case.hpp` | The interface every use case implements |
| `use_cases/endoscopy/` | Endoscopy use case: preprocessing, inference, `config.json`, `prepare_data.py` |
| `use_cases/synthetic/` | Synthetic use case and its `config.json` |
| `cpp/CMakeLists.txt` | Builds the C++ application and its tests |
| `tests/` | Tests, grouped as `common`, `policy` and `endoscopy` |

## Policy maps

A policy map holds one codec-independent value per cell:

| Value | Policy | Meaning | QP offset (`encode`) |
| --- | --- | --- | --- |
| 0 | `neutral` | No change | 0 |
| 1 | `protect` | Keep more quality | -4 |
| 2 | `protect_strong` | Keep much more quality | -8 |
| 3 | `deprioritize` | Spend fewer bits | +4 |
| 4 | `deprioritize_strong` | Spend many fewer bits | +8 |

Every use case emits maps under the same contract, defined in
[`use_cases/use_case.hpp`](use_cases/use_case.hpp), because the encoder pairs
frames and maps by arrival order:

- a MONO8 image whose width and height are exactly those the use case declares
  for its maps; the grid can have any size and spans the whole frame;
- its data a `uint8` tensor in CUDA device memory of exactly width × height
  bytes, packed row-major, one value 0-4 per cell;
- the image header present, with the frame's capture timestamp;
- exactly one map per frame, in frame order, including frames where nothing was
  detected;
- `frame_id` set to the 1-based processed frame number, and the frame's capture
  time forwarded unchanged.

The policy sink checks every map against this contract. The first map that
breaks it, for example with a value above 4, a wrong size, host memory or an
unexpected `frame_id`, fails the run with a message that names the frame. The
use cases never choose QP values or codec block sizes.

### Adding a use case

The steps, also listed in [`use_cases/use_case.hpp`](use_cases/use_case.hpp),
for a use case `<name>`:

1. Implement `UseCase` in `use_cases/<name>/`, like the existing use cases'
   `pipeline.cpp`: its name, its own options, validation, and `build()`, which
   adds the operators from the RGB frames to the policy map and lists every
   tensor output it adds, the policy output included, as a device output.
2. Declare its factory, `make_<name>_use_case()`, at the end of
   `use_cases/use_case.hpp`.
3. Add `{"<name>", &make_<name>_use_case}` to `kUseCases` in
   [`main.cpp`](main.cpp).
4. Add its sources to `add_executable(context_aware_encoding ...)` in
   [`cpp/CMakeLists.txt`](cpp/CMakeLists.txt).
5. Add `use_cases/<name>/config.json` holding exactly the built-in defaults of
   its policy configuration, which `--cae-policy-config` replaces. Keep the two
   equal: add the file to the arguments of the `cae_policy_config` test in
   [`CMakeLists.txt`](CMakeLists.txt) and compare it with the defaults in
   `tests/policy/cae_policy_config_test.cpp`, as that test does for the existing
   use cases.
6. Install that `config.json` with an `install(FILES ...)` rule in
   [`CMakeLists.txt`](CMakeLists.txt).
7. Add its tests under `tests/` and register them in `tests/CMakeLists.txt`.

The policy sink, dumps and the encode tail need no change.

## Dependencies

- Linux on x86_64 or aarch64 with an NVIDIA GPU and a compatible driver.
- Holoscan SDK 5.1 or later, Core and Sensor I/O.
- CMake 4.0+, a C++20 compiler, CUDA toolkit, and TensorRT 10 or 11 development
  libraries (`nvinfer`, `nvinfer_plugin`, `nvonnxparser`). The Holoscan SDK
  container images include them. For the Debian packages, refer to the
  [TensorRT development packages](../endoscopy_tool_tracking/README.md#tensorrt-development-packages).
- zlib development files (`zlib1g-dev` on Ubuntu), which the policy dump uses to
  write its PNG views.
- For `--cae encode` only: an installed holoscan-multimedia package that
  provides `PolicyMapToDeltaQpOp` and the delta-QP map input of
  `VideoEncoderOp` (the CMake targets `holoscan::policy_map_to_delta_qp_op` and
  `holoscan::video_encoder_op`; configuring with `CAE_ENABLE_ENCODE=ON` against
  a package without them fails), and a GPU with an NVENC encode engine.
- Python 3.12–3.14 and the CLI pinned in the repository's
  [requirements.txt](../../requirements.txt) for repository workflows.
- For the endoscopy use case: FFmpeg with the native `h264` decoder and
  libswscale for the one-time video conversion.

## Prepare the endoscopy sample

Once, from the repository root:

```bash
python3 applications/context_aware_encoding/use_cases/endoscopy/prepare_data.py \
  --output data/endoscopy --frames 300
```

This downloads the pinned
[NGC endoscopy sample](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara-holoscan/resources/holoscan_endoscopy_sample_data)
(version `20230222`), verifies its SHA-256 against the digest pinned in the
script before extracting anything, extracts the ONNX model and H.264 input, and
converts the video to contiguous 854×480 RGB24. The download is bounded by a
socket timeout and a 4 GiB size limit, and its errors never show the query
string of a redirected URL. `--frames 0` converts the whole clip,
`--archive /path/to/sample.zip` reuses a download (an archive given this way is
the user's own and is not checked against the pinned SHA-256),
`--ffmpeg /path/to/ffmpeg` selects the FFmpeg executable, and `--force` replaces
prepared assets. Prepared assets are installed together: if one cannot be
installed, the previous ones are restored. Without `--force`, a valid existing
video is kept, and the script prints a note when it holds a different number of
frames than `--frames` asks for. The application never downloads or converts
data at runtime. The script derives from the one in
[Endoscopy Tool Tracking](../endoscopy_tool_tracking/README.md#prepare-the-sample),
which describes the FFmpeg requirements on Jetson.

The model and sample video are provided by the Research Group CAMMA, IHU
Strasbourg, and the University of Strasbourg. Their terms are provided with the
NGC resource; they are downloaded separately from this source repository.

## Build and run

Install the repository tools as described in the repository
[Getting started](../../README.md#getting-started). Run the commands below from
the repository root.

```bash
export HOLOSCAN_CLI_BASE_IMAGE=nvcr.io/nvidia/clara-holoscan/holoscan:v5.1.0-cuda13
holoscan run context_aware_encoding
holoscan run context_aware_encoding ci
```

The `default` mode runs the endoscopy use case in `policy` mode on the prepared
sample. The `ci` mode runs the synthetic use case on ten synthetic frames and
needs no data; it implements the [shared CI contract](../../docs/ci.md). Pass
other options with `--run-args`, for example:

```bash
holoscan run context_aware_encoding \
  --run-args='--cae-policy-dump /workspace/holohub/data/cae-policy'
```

Add `--local` to build and run on the host. Use `--run-args='--help'` for every
option.

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--use-case NAME` | required | `endoscopy` or `synthetic` |
| `--cae policy\|encode` | `policy` | `encode` needs a build with `CAE_ENABLE_ENCODE=ON` |
| `--cae-policy-config FILE` | the use case's built-in defaults, which equal its `config.json` | Use-case policy configuration |
| `--cae-policy-dump DIR` | off | Write per-frame policy maps to a new directory |
| `--cae-output FILE` | required for `encode` | Elementary stream to write. It must not exist yet, not even as a dangling symlink, and its directory must exist and be writable; it is never overwritten |
| `--cae-codec h264\|hevc` | `hevc` | Codec, and the grid's block size: 16x16 or 32x32 |
| `--cae-qp N` | `28` | Constant QP, 0..51, of every block whose offset is 0 |
| `--cae-nv12-dump FILE` | off | `encode`: also write every encoded picture as raw `yuv420p`; the same rules as `--cae-output`, and a different file |
| `--data DIR` | `HOLOSCAN_INPUT_PATH` if set and not empty, else `data/endoscopy` | Directory with `BASENAME.rgb` and the use case's files |
| `--basename NAME` | `surgical_video` | Input stream stem; a file name without directories |
| `--count N` | `0` (whole video) | Frames to process |
| `--repeat true\|false` | `false` | Repeat a short video until `--count` is reached |
| `--period-ms N` | `33` | Replay period, 1..1000 ms |
| `--timeout-seconds N` | `300` | Stall allowance, 1..86400 s: the run fails when no policy map and no encoded access unit completes for N seconds, including the wait for the first one |
| `--synthetic true\|false` | `false` | Deterministic test frames instead of a file; needs a positive `--count`, and `--basename` and `--repeat` are rejected with `true` |
| `--width N`, `--height N` | `854`, `480` | RGB dimensions, at most 854x480. `encode` needs at least 145x49 with `h264` and 129x33 with `hevc`, the smallest frames NVENC encodes |
| `--model FILE` | `DATA/tool_loc_convlstm.onnx` | `endoscopy`: ONNX model |
| `--engine-cache DIR` | `DATA/engines` | `endoscopy`: TensorRT engine cache |
| `-h`, `--help` | | Print the options and exit |

Every option takes exactly one value and may be given at most once. `-h` and
`--help` are recognized wherever an option is expected, never as an option's
value, and print the help even when other arguments are invalid. The encode
options are rejected in `policy` mode, a use case's own options are rejected
with another use case, and neither output of `encode` may be the
`--cae-policy-dump` directory or lie inside it. Invalid options exit with status 2, before
anything runs.

`--timeout-seconds` bounds the time without progress, not the whole run, so a
long video needs no larger value; the first map may wait for a TensorRT engine
build, which counts against it.

A successful run prints the configuration at startup and a summary at the end:

```text
context_aware_encoding: use_case=endoscopy cae=policy class_threshold=0.5 mask_threshold=0.5 background=deprioritize classes=grasper:neutral,... dump=/workspace/holohub/data/cae-policy
context_aware_encoding: use_case=endoscopy expected=300
context_aware_encoding: cae=policy policies=300 verdict=PASS
```

## Endoscopy use case

The video is preprocessed and passed through the recurrent tool-tracking model
with TensorRT, which builds an engine on first use and caches it.
`InferenceToPolicyOp` reads the raw model outputs, FP32 probabilities `[1,7]`
and masks `[1,7,60,107]`, and emits one policy value for each of the 60x107 mask
cells, about 8x8 pixels each. The video must be 854x480.

A class covers a cell when its probability is at least `class_threshold` and its
mask value is at least `mask_threshold`. A covered cell takes that class's
policy; uncovered cells take `background_policy`. When several classes cover a
cell, protection wins: `protect_strong` > `protect` > `neutral` >
`deprioritize` > `deprioritize_strong`. A frame without detections produces a
complete background map.

[`use_cases/endoscopy/config.json`](use_cases/endoscopy/config.json) holds the
built-in defaults: every tool class `neutral` and the background
`deprioritize`. A configuration selected with `--cae-policy-config`:

```json
{
  "schema_version": 1,
  "class_threshold": 0.5,
  "mask_threshold": 0.5,
  "background_policy": "deprioritize",
  "classes": {
    "grasper": "protect",
    "bipolar": "protect_strong",
    "hook": "protect"
  }
}
```

- `schema_version` is required and must be `1`. Other fields are optional.
- Class keys are names or model class numbers in this order: `0` grasper,
  `1` bipolar, `2` hook, `3` scissors, `4` clipper, `5` irrigator,
  `6` specimen_bag. Names are case-insensitive. Unlisted classes are `neutral`.
- Policies are names or values `0`-`4`. Thresholds are in `[0, 1]`.
- Unknown fields, classes or policies, a class listed twice, malformed JSON and
  a UTF-8 byte order mark fail at startup with exit status 2.

A non-finite probability, or one outside `[0, 1]`, marks every cell of that
frame with `255`, and a non-finite mask value marks its own cell; the policy
sink then fails the run and names the frame.

## Synthetic use case

The synthetic use case needs no model. Cell `(row, col)` of frame `frame_id`
holds `((row + col) / band_width + frame_id) % 5`, so every policy value appears
in every frame and the pattern changes from frame to frame. It runs on every
frame size the application accepts (up to 854x480, and with `encode` no smaller
than the codec's minimum), which makes it the data-free check of the whole
pipeline, including `encode`.
[`use_cases/synthetic/config.json`](use_cases/synthetic/config.json) sets the
defaults:

```json
{
  "schema_version": 1,
  "grid_width": 27,
  "grid_height": 15,
  "band_width": 3
}
```

`grid_width`, `grid_height` and `band_width` are 1..1024.

## Policy dumps

`--cae-policy-dump DIR` writes diagnostic files to a new directory:

| File | Contents |
| --- | --- |
| `README.md` | A guide to the dump: layout, color legend, and how to read the raw values |
| `manifest.json` | Use case, map geometry, source size, cell-to-pixel rule, policy legend, view palette and the configuration used |
| `frames.jsonl` | One line per frame: `frame_id`, `capture_timestamp_ns` (the capture time on the application's clock in nanoseconds, or `null` if the map carries none), the map and view file names and per-policy cell counts |
| `policy/policy_NNNNNN.pgm` | One plain-text PGM (`P2`) per frame holding the policy values |
| `view/view_NNNNNN.png` | The same map at the source size, colored by policy for viewing |

`DIR` must not exist yet, and its closest existing parent must be a writable
directory; both are checked at startup. A relative `DIR` is resolved against the
working directory, which is the build directory under the CLI, so prefer an
absolute path such as `/workspace/holohub/data/...`.

Each PGM holds one map row per line; read the numbers in a text editor, because
image programs scale them to 0-255. Each source pixel takes the cell that
contains its centre. In the PNG views, `protect_strong` is dark blue, `protect`
light blue, `neutral` gray, `deprioritize` orange and `deprioritize_strong` red.
Dumping writes two files per frame; leave it off when measuring performance.

## Encoding (`--cae encode`)

`--cae encode` encodes every replayed frame with the policy map computed from it:

| Operator | Source | Role |
| --- | --- | --- |
| `RgbToNv12Op` | this application | Converts each RGB24 frame to 8-bit NV12 (BT.709, limited range) in device memory. |
| `PolicyMapToDeltaQpOp` | holoscan-multimedia | Maps each policy value to its QP offset and averages it over every 16x16 macroblock (H.264) or 32x32 coding tree block (HEVC). |
| `VideoEncoderOp` | holoscan-multimedia | Encodes each frame at constant QP with its grid as the delta-QP map. |
| `EncodedStreamWriterOp` | this application | Appends every access unit to the output elementary stream. |

The encoder pairs frames and maps by arrival order. Every connection is lossless
and every stage emits exactly one sample per frame, so the n-th frame is encoded
with the n-th map. A frame reaches the encoder long before its map, so both
encoder inputs use a 16-deep blocking connection. Adaptive quantization and
lookahead are off while a map is in use. The stream has an IDR picture every 30
frames (GOP 30, IPPP) and is tagged 30 fps, the sample video's rate, whatever
`--period-ms` is: that option paces only the replay.

Build with `CAE_ENABLE_ENCODE=ON` and the holoscan-multimedia installation on
`CMAKE_PREFIX_PATH`:

```bash
cmake -S applications/context_aware_encoding -B build/cae \
  -DCAE_ENABLE_ENCODE=ON \
  -DCMAKE_PREFIX_PATH=/path/to/holoscan-multimedia/install
cmake --build build/cae --parallel
./build/cae/context_aware_encoding --use-case endoscopy --data data/endoscopy \
  --cae encode --cae-output cae.hevc
```

A successful run adds the encoder's settings at startup and the encoded count at
the end:

```text
context_aware_encoding: cae=encode codec=hevc qp=28 output=cae.hevc
context_aware_encoding: cae=encode policies=300 encoded=300 verdict=PASS
```

## Tests

The CLI supplies the repository's CTest driver. In a container, with
`HOLOSCAN_CLI_BASE_IMAGE` selected:

```bash
holoscan test context_aware_encoding --no-xvfb \
  --cmake-options='-DCAE_ENDOSCOPY_DATA_DIR=/workspace/holohub/data/endoscopy'
```

For host tests, add `--local` and set `CAE_ENDOSCOPY_DATA_DIR` to the host path.
Add `-DCAE_ENABLE_ENCODE=ON` and the holoscan-multimedia installation on
`CMAKE_PREFIX_PATH` to include the encode tests.

| Group | Tests |
| --- | --- |
| SDK-free | Endoscopy data preparation: the pinned SHA-256 of the download, its size limit and error messages, all-or-nothing installation and the kept-video note, with a fake FFmpeg and a mocked download; parsing and errors of both policy configurations |
| `policy` | The exact `InferenceToPolicyOp` kernel (thresholds, overlap priority, corners, invalid values) and the operator in a compiled graph, including its failures on late, skipped or malformed masks and a missing capture time |
| `common` | The policy sink in a graph: good maps, and the failure on a bad value, frame number, size or memory kind. The RGB-to-NV12 kernel against a BT.709 reference, and the operator in a graph with its back-pressure and output layout. The application: every command-line rule and message, dump and output paths, and a synthetic run that checks every dumped map against the band formula. With encode: synthetic H.264 and HEVC encodes with one picture per frame and a single leading IDR, an encoder input equal to a BT.709 reference of the synthetic frames, and a bitstream that changes with the policy map |
| `endoscopy` | TensorRT engine caching and malformed engines. With `CAE_ENDOSCOPY_DATA_DIR`: the real model, with dumps checked for frame identity, capture times, geometry and every view pixel; with encode as well, real HEVC and H.264 encodes in which protecting the tools and deprioritizing the background makes the stream smaller than a neutral run's |

GPU tests require CUDA and report themselves as skipped when no CUDA device is
present; the runs that encode are skipped as well when NVENC
(`libnvidia-encode.so.1`) is unavailable. The endoscopy data tests need at least three prepared frames, and the
encode test needs 30, so prepare with `--frames 30` or more (the default, 300,
is enough).

## Standalone build

Build and run the C++ executable without the CLI (tests disabled). Omit
`holoscan_ROOT` for an SDK installed under `/usr`:

```bash
cmake -S applications/context_aware_encoding -B build/cae-standalone \
  -Dholoscan_ROOT="$HOLOSCAN_SDK_ROOT" \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DBUILD_TESTING=OFF
cmake --build build/cae-standalone --parallel
./build/cae-standalone/context_aware_encoding --use-case synthetic --synthetic true --count 30
```
