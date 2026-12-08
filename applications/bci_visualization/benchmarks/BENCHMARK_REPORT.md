# BCI visualization: Holoscan SDK 5 benchmark

This report describes the Holoscan SDK 5 BCI application measured on an x86_64 RTX A5000
workstation and on [IGX Thor](https://www.nvidia.com/en-us/edge-computing/products/igx/) with integrated and RTX PRO 6000 GPUs. For migration
context, see the [Holoscan SDK 4.6 and 5 comparison](BENCHMARK_COMPARISON.md).

The measured app is the historical Holoscan SDK 5 revision `9e41765`, using its VTK **volume
view**.
Each run replayed the first 300 samples of the pinned recording; the first establishes
the baseline, leaving 299 reconstructed volumes. Five valid trials were completed
per GPU and replay mode, headlessly at 1024×768.

```mermaid
flowchart LR
    A[SNIRF replay] --> B[Reconstruction] --> C[Volume conversion] --> D[VTK volume view]
    A -. source-to-volume measurement .-> C
```

## Results

Source-to-volume latency includes upstream work, scheduling and queueing. Values are
medians of the five trial medians; p95 is the median of the trial p95s. Throughput
is measured between the first and last produced volumes, excluding startup before
the first volume. Delayed first volumes and subsequent catch-up can make this rate
exceed the recording cadence; see the [timing audit](BENCHMARK_COMPARISON.md#realtime-throughput-timing-audit).
Rendered volumes count
distinct IDs for which VTK `Render()` returned, not physical display presentation.

| Platform | CPU | GPU | Replay | Source to volume median / p95 | Volumes/s | Rendered median (range), of 299 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| IGX Thor | Arm Neoverse-V3AE | Integrated | Fast | 211 / 224 ms | 4.73 | 296 (296–297) |
| IGX Thor | Arm Neoverse-V3AE | Integrated | Realtime | 221 / 232 ms | 4.52 | 297 (297–297) |
| IGX Thor | Arm Neoverse-V3AE | RTX PRO 6000 | Fast | 59 / 138 ms | 11.22 | 129 (124–134) |
| IGX Thor | Arm Neoverse-V3AE | RTX PRO 6000 | Realtime | 31 / 32 ms | 3.97 | 284 (252–284) |
| x86_64 workstation | Intel Core i9-13900K | RTX A5000 | Fast | Not recorded | Not recorded | 294 (median) |
| x86_64 workstation | Intel Core i9-13900K | RTX A5000 | Realtime | Not recorded | Not recorded | 295 (median) |

See the [NVIDIA IGX Thor system overview](https://docs.nvidia.com/igx/user-guide/latest/OV/thor/system-overview-t7000.html) for more details on the IGX platform.

RTX fast replay renders fewer distinct volumes than are produced. Realtime replay
follows recording timestamps, and queued work can drain after the source finishes;
its measured volume rate is not an isolated compute-capacity measurement.

## x86_64 workstation results

Five valid trials per mode produced 299 volumes each. The median distinct volumes
rendered were 294 fast and 295 realtime. Median source-to-render host intervals were
246.20 ms fast and 134.46 ms realtime; median copy intervals were 62.25 ms and
52.47 ms, respectively. Source-to-render ends at the timestamp recorded after VTK
`Render()` returns. The copy interval starts when the view accepts the volume and
ends after the GPU-to-host copy and assignment into VTK's host array; it includes
initial view configuration when needed and excludes the subsequent render.

## Evidence and interpretation

The input is dataset revision `fe75bc160f929e680d1e6ef04cd42139782cb8ec`, with
`flow_2` assets. The first 300 sample timestamps span 79.535 seconds (about 3.76 Hz);
the headset's nominal cadence is 4.75 Hz. Per-trial evidence, raw event traces, and
console logs are retained outside the repository. The [comparison report](BENCHMARK_COMPARISON.md)
contains system details, measurement provenance, Holoscan SDK 4.6 results, and limitations.

Host intervals include waits and synchronization and do not isolate individual GPU
kernels or physical display latency. The measurements do not establish visual
equivalence between renderers.
