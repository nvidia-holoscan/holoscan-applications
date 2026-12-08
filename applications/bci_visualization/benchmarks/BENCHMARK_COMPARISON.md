# BCI visualization: Holoscan SDK 4.6 and Holoscan SDK 5 comparison

This report compares the BCI Visualization Holoscan + Kernel Flow 2 app with its original Holoscan SDK 4 and
ClaraViz implementation [archived in HoloHub](https://github.com/nvidia-holoscan/holohub/tree/archive-4x/applications/bci_visualization).
For standalone results, start with [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).
The following compares the sense/think path through volume production and the
visualization output paths. Percentages compare the medians across five trials,
using Holoscan SDK 4.6 as the baseline.

## Comparison summary

The benchmark completed five valid 300-sample trials per SDK, GPU, and replay mode on
[IGX Thor](https://www.nvidia.com/en-us/edge-computing/products/igx/), plus five trials per mode and SDK on an x86_64 RTX A5000 workstation. The
Holoscan SDK 5 IGX Thor measurements use the pinned volume-view application listed below.

- **Upstream path:** Holoscan SDK 5 had lower median source-to-volume latency in all four IGX Thor
  GPU/replay conditions, approximately 82–97% lower, and its observed volume
  throughput ranged from approximately 13% lower to 39% higher. These
  are whole-path measurements that include scheduling and queueing; event logging
  overhead differs between SDKs. Throughput excludes startup before the first volume
  and includes subsequent catch-up, so it does not establish compute capacity.
- **Frame retention:** The Holoscan SDK 5 application’s VTK visualization path
  rendered fewer distinct volumes on the RTX PRO 6000 than the 4.6 ClaraViz path,
  especially during fast replay (43% compared to 99% retention). Integrated-GPU
  retention was slightly higher than in the Holoscan SDK 4.6 application
  (99% compared to 97–98%).
  A retained volume is a distinct reconstructed volume counted once at the measured
  output: a tagged ClaraViz color buffer forwarded toward HoloViz, or a volume for
  which VTK `Render()` returned. These endpoints do not confirm physical display
  presentation.
- **Renderer comparison limitations:** ClaraViz color-buffer completion and VTK `Render()` return are
  different host-side endpoints. The results do not establish a renderer-speed
  ranking or physical display latency. The rebased app's current surface-view default
  is a different workload from this pinned volume-view benchmark. Retained volumes
  show how much computed data reached each output path, but do not pinpoint the
  bottleneck or provide a photon-to-glass measurement.

## Experiment design and architecture

Both versions replay the same pinned 300-sample recording and produce 299 volumes.
Fast replay runs as quickly as the pipeline allows; realtime replay follows recorded
timestamps. Five valid trials per condition are summarized below. Source-to-volume
events measure the upstream path including scheduling and queueing; renderer endpoints
are different and do not measure physical display presentation.

The original application uses Holoscan SDK 4 operators and ClaraViz with HoloViz.
The port uses Holoscan SDK 5 Python operators and replaces that rendering path with
VTK, which offers rich features and widespread open-source adoption. Its host-memory
input requires a GPU-to-CPU copy; the renderer can use GPU acceleration. These changes,
scheduling, and instrumentation differ together, so measured
differences cannot be attributed to an individual component.

```mermaid
flowchart LR
    A[SNIRF replay] --> B[Reconstruction] --> C[Volume conversion] --> D[ClaraViz] --> E[HoloViz]
```

```mermaid
flowchart LR
    A[SNIRF replay] --> B[Reconstruction] --> C[Volume conversion] --> D[VTK volume view]
```

## Workload and evidence

The measured workload is the first 300 samples of the pinned Kernel Flow SNIRF recording
listed in the revision table, using the `flow_2`
reconstruction assets and headless 1024×768 rendering. The first
sample establishes the reconstruction baseline, so every complete run produces 299
volumes. The recording's timestamps span 79.535 seconds for these samples: its actual
cadence is about 3.76 Hz, although the headset's nominal cadence is 4.75 Hz.

| Input | Revision or image ID |
| --- | --- |
| Dataset | `fe75bc160f929e680d1e6ef04cd42139782cb8ec` |
| Holoscan SDK 4.6 HoloHub source | `a7400cdc4275d519e28fa0a2d67ab9eb757f4cb2` |
| Holoscan SDK 5 application | `9e41765` |
| Holoscan SDK 4.6 development base | `nvcr.io/nvidia/clara-holoscan/holoscan:v4.6.0-cuda13` |
| Holoscan SDK 4.6 development base manifest | `sha256:1dadbf34350ede293b3eba7d7fe69f67d27a8da7160dc50da299fb6c302f4e5d` |
| Holoscan SDK 4.6 x86_64 validation image | `sha256:0cbb56fc1228092934da1a389a2b545b32fd670a5fe927fcf684bfed1f4a9a49` |
| Holoscan SDK 5 x86_64 image | `sha256:1ed9e6d7ed6b99fdb99d9009faf38bb961b5b9d08f38c2d53ba8c03f8ee31248` |
| Holoscan SDK 4.6 Thor image | `sha256:08bc8c20f8cfb23c84657358572d0e4a629433342eab5ff542fac4a853bc7c72` |
| Holoscan SDK 5 Thor image | `sha256:b4037e00f2fffbe5e3974602dba912160b3f0bacd93458bf787dbbb338dbd103` |

The Holoscan SDK 4.6 benchmark adapter counts source and volume events, forwards ClaraViz color
buffers, and stops the graph after a color buffer arrives following the final volume.
The Holoscan SDK 5 source is the pinned BCI port with optional benchmark
instrumentation. It records frame IDs at source, volume production, and VTK render
completion. Both versions use the same real data; the SNIRF and Jacobian SHA-256
values match `dataset_checksums.json` on the x86_64 system, and the pinned manifest
was verified on IGX Thor.
The results establish real-data replay completion and observed renderer activity;
they do not measure physical display presentation or visual equivalence between
ClaraViz and VTK.

## Test systems and setup

| System class | CPU | Architecture and GPU | Rendering and workload |
| --- | --- | --- | --- |
| GPU workstation | Intel Core i9-13900K | x86_64, RTX A5000 (24 GiB VRAM) | Headless 1024×768; 300 recorded samples; fast and timestamp-paced replay |
| IGX Thor with integrated GPU | 14-core Arm Neoverse-V3AE | aarch64, integrated GPU | Same input and rendering configuration |
| IGX Thor with discrete GPU | 14-core Arm Neoverse-V3AE | aarch64, RTX PRO 6000 | Same input and rendering configuration |

CPU identification sources are documented in the [standalone report](BENCHMARK_REPORT.md#results).

The workstation trial matrix ran without competing GPU workloads. GPU selection on
Thor used separate integrated- and discrete-GPU runs; its Holoscan SDK 4.6 container used
CUDA minor-version compatibility with driver 580.00. CPU clock, system RAM usage, and
GPU clock state were not captured consistently across the runs, so this report makes no claim
that the systems were otherwise hardware-matched.

## x86_64 workstation: five trials per mode and app

All 20 measured trials completed 300 source frames, produced 299 volumes, and exited
successfully.

Comparison tables group all Holoscan SDK 4.6 columns first, followed by all Holoscan
SDK 5 columns. Each group uses the same metric or replay-mode order.

| Measure | Holoscan SDK 4.6 fast | Holoscan SDK 4.6 realtime | Holoscan SDK 5 fast | Holoscan SDK 5 realtime |
| --- | ---: | ---: | ---: | ---: |
| Complete trials | 5/5 | 5/5 | 5/5 | 5/5 |
| Source to last observed renderer output, median | 53.26 s | 80.20 s | 35.55 s | 79.66 s |
| ClaraViz color-buffer outputs per trial | 326–332 | 893–938 | — | — |
| Distinct volumes rendered, median | unknown | unknown | 294 | 295 |
| Produced volumes not rendered, median | unknown | unknown | 5 | 4 |
| VTK redraw rate, median | — | — | 10.14 FPS | 25.82 FPS |
| VTK copy host interval, median of trial medians | — | — | 62.25 ms | 52.47 ms |
| VTK post-copy render host interval, median of trial medians | — | — | 46.83 ms | 25.44 ms |
| Source to completed VTK frame, median of trial medians | — | — | 246.20 ms | 134.46 ms |

The run-level spans use different endpoints: first source publication to last
ClaraViz color-buffer output for 4.6, and first source publication to last accepted
VTK volume render for 5.x. They do **not** establish a renderer speed ranking.
Realtime playback is paced by this recording's 79.535-second timestamp span, which
masks differences in available throughput. The VTK intervals are host intervals;
they include waits and synchronization but do not isolate CUDA kernel time.

## IGX Thor observations

The table below contains one 300-frame trial per version, GPU, and mode. Every listed
trial completed all 300 source frames, produced 299 volumes, and exited cleanly.

| GPU and mode | Holoscan SDK 4.6: source to last color | Holoscan SDK 4.6: color outputs | Holoscan SDK 5: source to last render | Holoscan SDK 5: rendered / skipped | Holoscan SDK 5: copy / render median |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000, fast | 42.03 s | 350 | 41.32 s | 134 / 165 | 113.59 / 86.14 ms |
| RTX PRO 6000, realtime | 79.81 s | 4452 | 79.76 s | 253 / 46 | 129.06 / 44.17 ms |
| IGX Thor integrated, fast | 108.65 s | 352 | 83.85 s | 297 / 2 | 136.65 / 44.36 ms |
| IGX Thor integrated, realtime | 101.96 s | 352 | 83.10 s | 297 / 2 | 126.06 / 43.59 ms |

The Thor containers used the NVIDIA runtime. Integrated- and discrete-GPU trials
selected one GPU at a time.

Four additional RTX 5.x trials in each mode also produced all 299 volumes. Across
five **fast** trials, the view rendered 124–134 distinct volumes (median 129) and
skipped 165–175 (median 170). Median host copy intervals per trial ranged from
113.59 to 117.88 ms; median post-copy render intervals ranged from 86.14 to
89.77 ms. The large skip count is reproducible in this fast-replay configuration.

The five **realtime** RTX trials skipped 46, 47, 15, 15, and 15 volumes. Their
median host copy intervals were 129.06–137.89 ms and median post-copy render
intervals were 43.29–44.24 ms. This split in skipped-volume counts needs further
investigation; a single-trial value would obscure it.

An uninstrumented RTX fast control using the same EGL setting rendered 129
volumes in a 54.2-second app run. That equals the instrumented five-trial median
of 129, so JSONL event logging does not account for the large fast-replay skip
count in this check. It is a single control run, not a full overhead distribution.

Four additional integrated-Thor 5.x fast trials also produced all 299 volumes.
Across five trials, the view rendered 296–297 distinct volumes (median 296) and
skipped 2–3 (median 3). Median host copy intervals per trial ranged from 121.48
to 136.65 ms, and median post-copy render intervals ranged from 44.05 to 45.02 ms.
The RTX and integrated-GPU fast-replay skip counts differ markedly under the same
input; these measurements alone do not identify the scheduling or renderer cause.

## Interpretation and remaining measurement gaps

- An initial workstation 4.6 qualification failed with ClaraViz CUDA out-of-memory
  while competing GPU workloads held about 8.3 GiB of A5000 VRAM. The same real
  workload passed after those workloads stopped. The measured workstation matrix
  was then run without competing GPU workloads. This is a resource-contention
  constraint, not an Holoscan SDK 4.6 incompatibility.
- The earlier untagged ClaraViz trials, including the x86_64 runs, counted redraws
  without volume IDs. Those counts cannot establish distinct-volume retention.
  The tagged IGX Thor trials below identify distinct volumes at the ClaraViz output,
  using frame labels validated by diagnostic patterns. The differing renderer
  endpoints still prevent a direct renderer-latency ranking; an isolated
  common-volume replay would be needed to compare rendering engines.
- VTK's host copy and render intervals are substantial on all three GPU setups.
  CUDA/Nsight captures were outside this work and are needed to split GPU execution, synchronization,
  transfer, and renderer work. Profiler-attached results should not be merged with
  the ordinary timing trials.
- Thor RTX 5.x skipped many volumes in fast replay across five trials; the
  integrated GPU skipped only 2–3 across five fast trials. RTX realtime
  skipped-volume counts were bimodal. The five-trial completion results below
  provide the remaining retention counts.

Raw event traces and console logs are retained outside this repository.

## IGX Thor trials

The completed matrix contains five valid 300-sample trials for every SDK/GPU/replay
condition. All 40 included full-run records emitted 300 source samples, produced 299
volumes, completed the final output, and exited cleanly. All observations use the
pinned revisions in the table above. Per-trial evidence is retained
outside the report; image IDs and source revisions are documented above.

### Distinct volume retention

Each cell shows the median and range of unique volumes out of 299 across five trials.
The Holoscan SDK 4.6 endpoint counts tagged color buffers forwarded toward Holoviz; the Holoscan SDK 5
endpoint counts volumes for which `vtkRenderWindow.Render()` returned.

| Thor GPU | Replay | Holoscan SDK 4.6 forwarded | Holoscan SDK 5 rendered |
| --- | --- | ---: | ---: |
| Integrated | Fast | 292 (285–295) | 296 (296–297) |
| Integrated | Realtime | 290 (288–292) | 297 (297–297) |
| RTX PRO 6000 | Fast | 295 (293–298) | 129 (124–134) |
| RTX PRO 6000 | Realtime | 293 (292–296) | 284 (252–284) |

These counts describe retained frame IDs. They do not establish visual equivalence,
physical display presentation, or renderer speed.

### Per-renderer timing summaries

Values are medians of the five per-trial medians, with the range of those medians in
brackets. The Holoscan SDK 4.6 column reports volume-production-to-first-color-buffer time.
The Holoscan SDK 5 columns report the host copy, post-copy VTK render, and source-to-render
intervals. Per-trial p95 values are retained with the underlying evidence.

| Thor GPU | Replay | Holoscan SDK 4.6 volume to color (ms) | Holoscan SDK 5 copy (ms) | Holoscan SDK 5 VTK render (ms) | Holoscan SDK 5 source to render (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Integrated | Fast | 166.75 (164.11–233.95) | 123.12 (121.48–136.65) | 44.36 (44.05–45.02) | 384.93 (380.43–414.39) |
| Integrated | Realtime | 165.80 (164.63–167.43) | 130.89 (126.06–136.90) | 44.57 (43.59–46.46) | 414.65 (386.35–422.21) |
| RTX PRO 6000 | Fast | 38.20 (37.67–39.58) | 116.18 (113.59–117.88) | 87.25 (86.14–89.77) | 276.38 (270.50–293.96) |
| RTX PRO 6000 | Realtime | 45.67 (45.11–48.13) | 135.22 (129.06–137.89) | 43.74 (43.29–44.24) | 225.60 (223.07–228.52) |

### Pre-render pipeline latency and volume throughput

These values use paired source and volume event timestamps for frame IDs 1–299.
`Source to volume` ends when the volume-conversion operator emits a completed volume;
it includes upstream operator work, scheduling, and queueing, but does not isolate
the build-RHS, normalize, solver, or conversion stages. The table shows the median
of five per-trial medians and the median of five per-trial p95s. Volume throughput
is the median of five per-trial rates, each calculated as
`298 / ((t_volume_299 - t_volume_1) / 1e9)` using monotonic nanosecond timestamps.
The numerator counts the 298 intervals between 299 emitted volumes. This window
excludes startup before the first volume and includes subsequent catch-up.

*Note*: latency and throughput measure different things in this pipelined application.
Source-to-volume latency follows one sample through operator queues and processing;
throughput measures how frequently completed volumes emerge. Several samples can
be in flight together, so a sample can take more than a second to reach volume
emission while the pipeline emits multiple completed volumes per second.
For example, the integrated-GPU fast trial summary has 1.243 s median latency and
3.42 volumes/s throughput, corresponding to an average output spacing of about
0.292 s. This does not mean an individual reconstruction operator takes 1.243 s:
the interval includes waiting between operators, and the available events cannot
separate waiting from computation. GPU work may also be asynchronous; the volume
event marks host-side emission rather than independently verified GPU completion.

| IGX Thor GPU | Replay | Holoscan SDK 4.6 source to volume (median / p95 ms) | Holoscan SDK 4.6 volume/s | Holoscan SDK 5 source to volume (median / p95 ms) | Holoscan SDK 5 volume/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Integrated | Fast | 1,243 / 1,447 | 3.42 | 211 / 224 | 4.73 |
| Integrated | Realtime | 1,215 / 1,536 | 3.45 | 221 / 232 | 4.52 |
| RTX PRO 6000 | Fast | 354 / 400 | 10.74 | 59 / 138 | 11.22 |
| RTX PRO 6000 | Realtime | 1,088 / 1,115 | 4.56 | 31 / 32 | 3.97 |

#### Realtime throughput timing audit

Recalculation from the retained source and volume events for all 40 Thor trials
reproduced the source-to-volume latency and throughput summaries above. The first
volume was delayed in every trial; the realtime rates therefore describe a shorter
output window than the full source-to-final-volume run. The following ranges cover
all five Holoscan SDK 5 realtime trials per GPU. Times are relative to that trial's
first recorded source event; each output span is calculated within its own trial.

| IGX Thor GPU | First volume (s) | Last volume (s) | First-to-last volume span (s) | Median volumes/s |
| --- | ---: | ---: | ---: | ---: |
| Integrated | 19.178–19.451 | 82.951–86.912 | 63.773–67.460 | 4.52 |
| RTX PRO 6000 | 4.452–14.535 | 79.565–79.568 | 65.031–75.116 | 3.97 |

RTX realtime source events span 79.54 s, consistent with the recording. Integrated
realtime source events span 82.73–86.69 s, showing that publication also fell behind
the recording schedule. Neither GPU emitted the last volume before its final source
sample. Delayed first volumes and subsequent catch-up explain why the output-window
rates exceed the recording's roughly 3.76 Hz cadence. For RTX, two trials had their
first volume at 14.21–14.54 s and three at 4.45–4.49 s, so a single startup value
would hide the variation. The events establish these delays but do not isolate
their cause. Holoscan SDK 4.6 realtime first volumes also arrived late: 15.18–15.93 s
on the integrated GPU and 14.26–15.07 s on RTX.

The observed source-to-volume latency was lower for Holoscan SDK 5 in all four conditions.
Volume throughput was higher for Holoscan SDK 5 in three conditions and slightly lower on the
RTX PRO 6000 in realtime mode. Realtime throughput is affected by source pacing and
startup, catch-up, and queued work draining, so these figures are observed
output-window rates rather than isolated compute capacity. Per-trial source rates
and upstream metrics are preserved in the underlying evidence.

The event boundary is similar across versions: source timestamps are recorded after
publication, and volume timestamps after conversion emits the volume. Instrumentation
overhead is not identical: Holoscan SDK 5 flushes each JSONL event as it is recorded, while the
Holoscan SDK 4.6 adapter buffers events in memory and writes them after the run. Treat these as
directional whole-pipeline measurements; the available events do not attribute the
latency difference to individual operators.

The integrated fast Holoscan SDK 4.6 fifth trial is valid but has a higher volume-to-color
median (233.95 ms) and p95 (325.84 ms) than the preceding four trials. The cause was
not determined; GPU clock and temperature state were not recorded consistently.
Retain it in the five-trial result and treat that timing spread as an observed issue
for follow-up.

The Holoscan SDK 4.6 and Holoscan SDK 5 timing endpoints differ and must not be ranked against each
other. The 4.6 interval ends at ClaraViz's first completed color buffer; the 5.x
interval ends when VTK's host-side `Render()` call returns. Common-volume renderer
replay and profiler captures remain outside this benchmark scope.
