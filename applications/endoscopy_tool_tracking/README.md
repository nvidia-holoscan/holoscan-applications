# Endoscopy Tool Tracking

This application replays surgical video and tracks seven tool classes using the
CAMMA convolutional LSTM model. It uses Holoscan SDK 5.x typed ports and
compose/compile/run APIs. All custom operators are in this application directory.

```mermaid
flowchart LR
    R[RGB replay] --> P[Float32 preprocessing]
    P --> I[Recurrent TensorRT inference]
    I --> T[Tool masks and locations]
    I --> Q["Optional CAE<br>policy maps"]
    T --> S[Tracking completion]
    R --> C[Input completion and optional recording]
    R --> V[Optional HoloViz display]
    T --> V
```

The initial migration includes C++ file replay, visualization, and optional input
recording. Python, capture-card integrations, alternative renderers, shader
variants, and GXF recording formats are outside this first application.

## Dependencies

- Linux on x86_64 or aarch64 with an NVIDIA GPU and a compatible driver.
- Holoscan SDK 5.x Core and Sensor I/O; use a `main-5x` SDK installation.
- Holoscan Visualization for display builds, exporting
  `holoscan::visualization::op_holoviz` and `<holoscan/visualization/holoviz_op.hpp>`.
- CMake 4.0+, a C++20 compiler, CUDA toolkit, and TensorRT 10 development libraries
  (`nvinfer`, `nvinfer_plugin`, `nvonnxparser`).
- zlib development files (`zlib1g-dev` on Ubuntu), which the policy dump uses to
  write its PNG views.
- Python 3.12–3.14 and the CLI pinned in the repository's
  [requirements.txt](../../requirements.txt) for repository workflows.
- FFmpeg for the one-time video conversion.

The application uses a small model-specific inference operator because its
recurrent cell/hidden states must persist between frames. The SDK supplies Core
and Visualization. HoloViz accepts the original RGB tensor directly. The C++
executable has no Python runtime dependency; Python is used by the CLI, tests,
and optional sample-preparation utility.

## Prepare the sample

Once, from the repository root, with FFmpeg installed on the host:

```bash
python3 applications/endoscopy_tool_tracking/prepare_data.py \
  --output data/endoscopy --frames 300
```

This downloads the pinned
[NGC endoscopy sample](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara-holoscan/resources/holoscan_endoscopy_sample_data)
(version `20230222`), extracts the ONNX model and H.264 input, and converts the
video to contiguous 854×480 RGB24. The default limit is 300 frames (about 369 MB).
`--frames 0` converts the whole clip. Use `--archive /path/to/sample.zip` for an
existing download and `--force` to replace prepared assets or change the frame
limit. Existing valid assets are reused by default. A failed conversion leaves
previously prepared assets intact. Alternatively, supply an ONNX model and
RGB24 video directly. The application never downloads or converts data at runtime.

The model and sample video are provided by the Research Group CAMMA, IHU
Strasbourg, and the University of Strasbourg. Their terms are provided with the
NGC resource; they are downloaded separately from this source repository.

## Build and run

Install the repository tools as described in the repository
[Getting started](../../README.md#getting-started). Run the commands below from
the repository root.

### In a container

The CLI builds and runs in a container by default. Select the Holoscan SDK image:

```bash
export HOLOSCAN_CLI_BASE_IMAGE=nvcr.io/nvidia/clara-holoscan/holoscan:v5.0.0-cuda13
holoscan run endoscopy_tool_tracking replay
holoscan run endoscopy_tool_tracking headless
holoscan run endoscopy_tool_tracking ci
```

Add `--dryrun --verbose` to preview the image and the build and run commands.

### On the host

Install the [dependencies](#dependencies) on the host and add `--local`:

```bash
holoscan run endoscopy_tool_tracking replay --local
```

The CLI finds an SDK installed under `/usr`, such as the Debian packages, by
default. For an SDK installed elsewhere or a source build, set
`HOLOSCAN_SDK_ROOT=/path/to/holoscan/install`.

### Modes and options

Every mode launches the C++ executable directly. `replay` and `headless` use the
prepared files in `data/endoscopy`; `ci` needs no sample data.

`replay` displays when an X11 or Wayland display is available, otherwise it runs
headless. To require a window, use `--run-args='--display true'`.

`ci` processes ten synthetic frames with inference explicitly disabled. This
mode implements the [shared CI contract](../../docs/ci.md); hosted CI validates
its build/run commands with dry runs and executes the SDK-free data-preparation
tests. The configured SDK job builds and runs this mode and the C++/CUDA tests.

Real tracking is enabled by default; a missing model is an error. TensorRT builds an
engine on first use. The cache is keyed by model contents, GPU, TensorRT version,
precision, and workspace settings. Invalid engines are rejected and rebuilt.
FP32 is the default because FP16 produced NaN predictions on GB10 / TensorRT
10.16. Invalid probabilities or coordinates fail the run instead of silently
producing empty overlays.

`--count 0` processes the entire prepared video once. `--repeat true` permits a
larger explicit count than the available video. Replay preserves order and applies
backpressure through inference. Completion waits for input consumption and both
tracking outputs; the optional display consumes the latest available frames.

Record the original input into a new directory:

```bash
holoscan run endoscopy_tool_tracking headless \
  --run-args='--count 30 --record-dir /workspace/holohub/data/endoscopy-recording'
```

The output is `data/endoscopy-recording/input.rgb` on the host, preserved through
the repository mount. With `--local`, use a host path instead. Existing recordings
are never overwritten. Use `--run-args='--help'` for model/cache paths, replay
timing, dimensions for synthetic tests, and timeout settings.

## Content-adaptive encoding policy

`--cae` adds content-adaptive encoding (CAE) to the existing pipeline. The model
decides which regions matter, and `--cae encode` turns those decisions into
per-block encoder QP offsets. The default, `--cae off`, adds no CAE operators to
the graph.

| Mode | Behavior |
| --- | --- |
| `off` | Default. No CAE operators are created. |
| `policy` | Requires inference. Generates one policy map per frame, validates it, counts it toward completion, and optionally dumps it. |
| `encode` | Everything `policy` does, plus each frame is encoded with its policy map as a per-block delta-QP map. Requires a build with `ENDOSCOPY_ENABLE_CAE_ENCODE=ON`; other builds reject it at startup. See [Encoding](#encoding---cae-encode). |

```mermaid
flowchart LR
    I[Recurrent TensorRT inference] -->|"probs, scaled_coords,<br>binary_masks"| T[Tool postprocessor]
    I -->|"probs [1,7]<br>binary_masks<br>[1,7,60,107]"| P[InferenceToPolicyOp]
    P -->|"policy: U8 map<br>[60,107]"| S["CaePolicySinkOp:<br>validation, counts<br>and optional dumps"]
```

`InferenceToPolicyOp` reads the raw model outputs: FP32 probabilities `[1,7]` and
masks `[1,7,60,107]`. It never uses the colored display overlay. For each of the
60x107 mask cells it emits one codec-independent policy value:

| Value | Policy | Meaning |
| --- | --- | --- |
| 0 | `neutral` | No change |
| 1 | `protect` | Keep more quality |
| 2 | `protect_strong` | Keep much more quality |
| 3 | `deprioritize` | Spend fewer bits |
| 4 | `deprioritize_strong` | Spend many fewer bits |

A class covers a cell when its probability is at least `class_threshold` and its
mask value is at least `mask_threshold`. A covered cell takes that class's
policy; uncovered cells take `background_policy`. When several classes cover a
cell, protection wins: `protect_strong` > `protect` > `neutral` >
`deprioritize` > `deprioritize_strong`. Numeric values never imply priority. A
frame without detections produces a complete background map. The application
never chooses QP values or codec block sizes.

### Policy configuration

`--cae-policy-config FILE` selects a JSON mapping. Without it, the built-in
defaults apply. They match [`cae_policy_default.json`](cae_policy_default.json):
every tool class `neutral` and the background `deprioritize`.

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

### Policy dumps

`--cae-policy-dump DIR` writes diagnostic files to a new directory:

| File | Contents |
| --- | --- |
| `README.md` | A guide to the dump: layout, color legend, and how to read the raw values |
| `manifest.json` | Map geometry, source size, cell-to-pixel rule, policy legend, view palette and the configuration used |
| `frames.jsonl` | One line per frame: `frame_id` (processed frame number), `capture_timestamp_ns` (see [Frame identity and failures](#frame-identity-and-failures)), the map and view file names and per-policy cell counts |
| `policy/policy_NNNNNN.pgm` | One 107x60 plain-text PGM (`P2`) per frame holding the policy values |
| `view/view_NNNNNN.png` | The same map at the source size (854x480), colored by policy for viewing |

`DIR` must not exist yet, and its closest existing parent must be a writable
directory; both are checked at startup. A relative `DIR` is resolved against the
working directory, which is the build directory under the CLI, so prefer an
absolute path such as `/workspace/holohub/data/...`. Symlinks are followed before
`..` is applied, as the system does when it opens the path. The startup line
shows the resolved path as `dump=...`.

Each PGM is plain text: open it in a text editor to read the policy numbers,
one map row per line. Image viewers show it in gray, from black (0) to white
(4), but image programs scale the values to 0-255 when they load the file, so
read the numbers from the text. Source pixel `x` lies in policy column
`floor((2x+1)*107/(2*854))` and pixel `y` in row `floor((2y+1)*60/(2*480))`:
each pixel takes the cell that contains its centre. The cells are the model's
mask cells, about 8x8 pixels.

Each view is an indexed-color PNG. Every pixel holds the policy value of the cell
that covers it, and the palette colors it:

| Policy | Color |
| --- | --- |
| `protect_strong` | Dark blue |
| `protect` | Light blue |
| `neutral` | Gray |
| `deprioritize` | Orange |
| `deprioritize_strong` | Red |

Dumping writes two files per frame on the sink's thread; leave it off when
measuring performance.

To run the example below, first save the configuration example above as
`data/my_policy.json` in this repository. The container sees it as
`/workspace/holohub/data/my_policy.json`.

```bash
holoscan run endoscopy_tool_tracking cae_policy \
  --run-args='--cae-policy-config /workspace/holohub/data/my_policy.json --cae-policy-dump /workspace/holohub/data/cae-policy'
```

A successful run prints the policy configuration at startup, then the standard
summary and one CAE line:

```text
endoscopy_tool_tracking: cae=policy class_threshold=0.5 mask_threshold=0.5 background=deprioritize classes=grasper:protect,bipolar:protect_strong,hook:protect,scissors:neutral,clipper:neutral,irrigator:neutral,specimen_bag:neutral dump=/workspace/holohub/data/cae-policy
endoscopy_tool_tracking: expected=300 consumed=300 tracked=300 inference=on verdict=PASS
endoscopy_tool_tracking: cae=policy policies=300 verdict=PASS
```

### Encoding (`--cae encode`)

`--cae encode` runs the policy pipeline and encodes every replayed frame with the
policy map computed from it. Two branches leave the replayer and meet at the
encoder:

```mermaid
flowchart LR
    R[Replayer RGB] --> N[RgbToNv12Op]
    N -->|"frame: NV12<br>device memory"| E[VideoEncoderOp]
    R --> I[Preprocessor + recurrent inference]
    I --> P[InferenceToPolicyOp]
    P -->|"policy: U8<br>[60,107]"| C[PolicyMapToDeltaQpOp]
    P --> S[CaePolicySinkOp]
    C -->|"delta_qp: int8 grid<br>device memory"| E
    E -->|"packets"| W[EncodedStreamWriterOp]
```

| Operator | Source | Role |
| --- | --- | --- |
| `RgbToNv12Op` | this application | Converts each RGB24 frame to 8-bit NV12 (BT.709, limited range) in device memory, each row padded to a 256-byte pitch. |
| `PolicyMapToDeltaQpOp` | holoscan-multimedia | Maps each policy value to a QP offset and averages it over every 16x16 macroblock (H.264) or 32x32 coding tree block (HEVC). |
| `VideoEncoderOp` | holoscan-multimedia | Encodes each frame at constant QP with its grid as the NVENC delta-QP map. NVENC reads the map from host memory; the encoder copies the converter's device grid to the host itself. |
| `EncodedStreamWriterOp` | this application | Appends every access unit to the output elementary stream and counts it toward completion. |

The encoder pairs frames and maps by arrival order. Every connection is
lossless and every stage emits exactly one sample per frame, so the n-th frame is
encoded with the n-th map. A frame reaches the encoder long before its map, which
goes through inference, so both encoder inputs use a 16-deep blocking connection.
That depth overrides the encoder's default input depth of 1.

Build with an installed holoscan-multimedia package that provides
`PolicyMapToDeltaQpOp` and the delta-QP input of `VideoEncoderOp` (Holoscan SDK
5.1 or later). Running it also needs a GPU with an NVENC encode engine; some
GPUs that run tracking have none.

```bash
cmake -S applications/endoscopy_tool_tracking -B build/endoscopy-cae \
  -DENDOSCOPY_ENABLE_CAE_ENCODE=ON \
  -DCMAKE_PREFIX_PATH=/path/to/holoscan-multimedia/install \
  -DENDOSCOPY_ENABLE_VISUALIZATION=OFF
cmake --build build/endoscopy-cae --parallel
./build/endoscopy-cae/endoscopy_tool_tracking --data data/endoscopy --display false \
  --cae encode --cae-output cae.hevc
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--cae-output FILE` | required | Elementary stream to write (`.hevc` or `.h264`). Must not exist; never overwritten. |
| `--cae-codec h264\|hevc` | `hevc` | Codec, and the grid's block size: 16x16 or 32x32. |
| `--cae-qp N` | `28` | Constant QP, 0..51, of every block whose offset is 0. |
| `--cae-nv12-dump FILE` | off | Also write every encoded picture as raw `yuv420p`. Must not exist, and must not be the `--cae-output` file. |

The encode options are rejected in other modes.

`--cae-policy-config` and `--cae-policy-dump` work as in `policy` mode. Each
policy maps to a QP offset: `neutral` 0, `protect` -4, `protect_strong` -8,
`deprioritize` +4, `deprioritize_strong` +8. Adaptive quantization and lookahead
are off while a map is in use, and the GOP is 30 frames (IPPP).

### Frame identity and failures

Every link from the replayer to the policy sink is lossless, and every stage
publishes exactly one output per input. A sample's Holoscan publication sequence
is therefore its 1-based processed frame number. This equals the source frame
number unless `--repeat true` loops the video; frame 301 of a 300-frame clip is
source frame 1. `InferenceToPolicyOp` requires the probability and mask samples
to carry the same sequence, increasing by exactly one, and publishes it as the
policy sample's `frame_id`. Its image header's `device_sequence` stays zero
because that field is reserved for a sensor's own counter. In `encode` mode the
encoder pairs frames and maps by arrival order, which the lossless links and the
one-output-per-input stages keep aligned.

The policy sample, its image header and `frames.jsonl` carry the replayed
frame's capture time. The replayer stamps each frame with its clock time. The
preprocessing and inference operators run once per input and stamp their outputs
with their activation time, which for an input-triggered activation is the
capture time of the triggering sample, so that time passes through unchanged and
`InferenceToPolicyOp` forwards it. Consecutive maps are one replay period apart
unless the replayer runs late: a late clock activation takes only the latest due
tick, so the gap can then span several periods. `frame_id` stays contiguous, so
match a policy map to its video frame by `frame_id`.

The operator runs entirely on the GPU and never waits on the host. A non-finite
probability, or one outside `[0, 1]`, marks every cell of that frame with `255`.
A non-finite mask value marks its own cell with `255`. Consumers must reject any
value above `4`. The policy sink fails the run and names the frame. Layout
errors, mismatched or noncontiguous frame sequences, and output-pool exhaustion
also fail the run with the frame number.

## Tests

The CLI supplies the repository's CTest driver; `holoscan test` takes no mode.
In a container, with `HOLOSCAN_CLI_BASE_IMAGE` selected:

```bash
holoscan test endoscopy_tool_tracking --no-xvfb \
  --cmake-options='-DENDOSCOPY_ENABLE_VISUALIZATION=ON;-DENDOSCOPY_DATA_DIR=/workspace/holohub/data/endoscopy'
```

For host tests, add `--local` and set `ENDOSCOPY_DATA_DIR` to the host path.

The suite covers invalid arguments, truncated RGB streams, repeated replay,
recording byte fidelity, preservation of input files, data-preparation failures,
cache invalidation, malformed TensorRT engines, invalid model outputs, and CUDA
mask composition. CAE tests cover policy configuration parsing and errors, the
exact policy kernel, including thresholds, overlap priority, corners and invalid
values, the operator in a compiled graph, and CAE command-line validation. When
`ENDOSCOPY_DATA_DIR` is set, the real model test creates a fresh engine, reuses
it, and verifies recovery from a corrupt cache. It also runs `--cae policy` with
dumps and checks frame identity, map geometry, policy values, every view pixel
and palette, and the dump's `README.md`. That test
requires at least three prepared frames. GPU tests require CUDA even in a headless build.

With `ENDOSCOPY_ENABLE_CAE_ENCODE=ON`, the suite also checks the RGB-to-NV12
kernel against a BT.709 reference, including odd frame sizes and row padding,
that the converter waits for a free output buffer when a consumer holds them
all, and the encode options. With `ENDOSCOPY_DATA_DIR` set as well, it encodes 30
real frames three times: in HEVC with every policy `neutral`, in HEVC with every
tool class `protect` and the background `deprioritize`, and in H.264 with the
same mapping. It checks every frame is converted and encoded, the streams'
parameter sets, one coded picture per frame starting with an IDR picture, that
both HEVC runs encoded the same pictures, and that the second HEVC stream is
smaller.

Mask composition is deterministic and uses straight alpha for current HoloViz.
It preserves tool thresholds, palette, and coordinates but is not expected to be
pixel-identical to the older HoloHub premultiplied overlay.

The application was validated on aarch64 (GB10) with Holoscan SDK 5.0.0 at
`main-5x` commit `e5191121d`, CUDA 13.0, and TensorRT 10.16.1. Headless inference
and HoloViz rendering under Xvfb completed 300 real video frames. x86_64 and
native Wayland have not yet been exercised.

CAE policy generation was validated on aarch64 (Jetson AGX Thor, JetPack 7.2.1,
driver 595.78) in the `nvcr.io/nvidia/clara-holoscan/holoscan:v5.0.0-cuda13`
container. All tests passed, and `--cae policy` produced 300 contiguous,
valid policy maps from the prepared sample.

## Standalone build

As an advanced option, build and run the C++ executable without the CLI or
Python (tests disabled). Omit `holoscan_ROOT` for an SDK installed under `/usr`:

```bash
cmake -S applications/endoscopy_tool_tracking -B build/endoscopy-standalone \
  -Dholoscan_ROOT="$HOLOSCAN_SDK_ROOT" \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DENDOSCOPY_ENABLE_VISUALIZATION=OFF \
  -DBUILD_TESTING=OFF
cmake --build build/endoscopy-standalone --parallel
./build/endoscopy-standalone/endoscopy_tool_tracking --data data/endoscopy --display false
```

Choose explicit CUDA architectures when building for other GPUs. Setting
`ENDOSCOPY_ENABLE_VISUALIZATION=OFF` removes the display dependency entirely.
