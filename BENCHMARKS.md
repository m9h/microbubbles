# CUDA beamforming benchmarks

The harness has reported CUDA correctness and memory results on a DGX Spark
(GB10); stable timing and archived JSON reports remain outstanding. See the
[hardware results below](#reported-gb10-results). CPU tests check the measurement
protocol, not CUDA correctness, throughput, or total GPU memory.

## Run on a CUDA host

From the repository root, install the extra matching the host and run both real
CUDA checks before collecting measurements:

```bash
uv sync --frozen --extra mach-cuda12
ULM_TEST_CUDA=1 .venv/bin/python -m unittest tests.test_beamform_compound tests.test_benchmark -v
.venv/bin/python -m ultratrace_ulm.benchmark \
  --output outputs/cuda-benchmark-small.json \
  --frames 16 --angles 4 --rows 2 --cols 4 --samples 512 --elev-planes 3 \
  --chunks 1 2 4 8 --warmups 1 --repeats 5 --seed 3
```

Use `mach-cuda13` for a CUDA 13 host. The installed environment's Python is used
for every child process. The [GB10 validation report](https://github.com/m9h/microbubbles/pull/2#issuecomment-6454827137)
used a local MACH 0.2.1 source build on aarch64 because the available PyPI wheel
was x86_64-only; the extra alone did not supply MACH on that machine. That report
used CuPy 14.2.0, so it is not validation of the exact locked dependency set.
The command generates deterministic complex64 random
IQ and zero transmit delays locally; it does not download the 96 GB sample.
It is a numerical/performance fixture, not a physical microbubble simulation.

Increase frames and aperture to study scaling, for example:

```bash
.venv/bin/python -m ultratrace_ulm.benchmark \
  --output outputs/cuda-benchmark-larger.json \
  --frames 128 --angles 9 --rows 8 --cols 32 --samples 512 --elev-planes 25 \
  --chunks 1 2 4 8 16 --warmups 2 --repeats 7 --seed 3
```

Compare multiple frame counts on the same otherwise idle device; record each
run in a separate file. The synthetic aperture sets the azimuthal grid width,
and `--elev-planes` sets its height. The full acquisition config, actual grid
dimensions, input hash, shapes, dtypes, seed, package versions, GPU model and
capacity, compute capability, CUDA runtime/driver versions, selected environment
settings, git revision, and dirty flag are recorded in the JSON report.

## Measurement protocol

Each reference and each chunk setting runs sequentially in a fresh interpreter.
No setting inherits another setting's CUDA context or memory pool. CuPy's disk
kernel cache can be reused across processes: warm-up is **not** a guaranteed
cold compilation measurement. Each worker performs a small device allocation
and synchronizes before constructing its host fixture. This initialization is
outside timed calls and addresses the intermittent first-allocation failure
reported on GB10 after large NumPy allocations.

1. Build a reference in its own process by copying each real MACH angle result
   to the host and summing in complex64. Use single-frame GPU batches so the
   reference does not require the largest measured batch to fit. Validate that
   the reference is finite, nonzero, and agrees with GPU compounding.
2. For each setting, construct the same fixture and record warm-up wall times
   separately. Synchronize the device immediately before and after every timed
   call. Repeated measurements include preprocessing, geometry, GPU transfers,
   beamforming, and host output construction inside `beamform_iq`; they exclude
   fixture creation, process startup, output serialization, and comparison.
3. Keep the pool warm between timed repetitions. Drop each returned image and
   grid before starting the next call. Report every repeat plus its median.
4. After timing, synchronize and free idle CuPy pool blocks. Run one additional
   memory-instrumented call with warmed kernels. Observe the pool immediately
   after every allocation, including reuse. This instrumentation is excluded
   from the timing samples.
5. Save that call's output to a temporary file, then compare it with the common
   reference in the coordinator. Require matching shape, complex64, finite
   values, a nonzero reference, and elementwise
   `abs(actual - reference) <= atol_effective + 2e-6 * abs(reference)`, with
   `atol_effective = 1e-6 + 1e-5 * max(abs(reference))` across the whole reference.
   Record `reference_max_abs`, `atol_effective`, maximum absolute error and
   relative L2 error. The magnitude-scaled floor accommodates the discrepancies
   reported for the larger GB10 fixture. It is more permissive for weak voxels
   than a purely local relative tolerance and is specific to this benchmark.
   The separate small CUDA composition test retains its original tolerances.

This checks compounding, batching and layout against the same MACH kernel. It
does not independently validate the beamforming physics, SVD cutoffs, detections,
or tracks. Validation uses the separate memory pass, not every timed repetition.

## Memory fields and limits

| JSON field under each case's `memory` | Meaning |
| --- | --- |
| `cupy_pool_live_peak_bytes` | Maximum bytes in use in the observed CuPy pool during the extra memory pass. Includes allocation rounding. |
| `cupy_pool_reserved_peak_bytes` | Maximum total pool bytes, including unused cached blocks, during that pass. |
| `cupy_pool_live_after_bytes` | Pool bytes still in use after the call returns and synchronizes. |
| `cupy_pool_reserved_after_bytes` | Pool bytes retained after that call. |
| `process_peak_rss_bytes` | Worker process RSS high-water mark through measurement, including imports, fixture construction, warm-up and repetitions, before saving output. `null` where `resource` is unavailable. |

The device fields use CuPy's [allocator context](https://docs.cupy.dev/en/stable/reference/generated/cupy.cuda.using_allocator.html)
and [pool counters](https://docs.cupy.dev/en/stable/reference/generated/cupy.cuda.MemoryPool.html).
They cover allocations routed through that pool in the beamforming thread.
CUDA contexts, direct kernel/library allocations, other allocators (including
PyTorch), and other processes are **not** included. These are not total VRAM
peaks; use an external device profiler when total device memory is needed.
Reserved minus live peaks is not a simultaneous cached-memory measurement.

Host RSS is an absolute process-lifetime high-water mark, not a per-call delta.
The reference worker's host angle copies and coordinator comparison are excluded
from measured workers. Peak RSS includes fixture-generation temporaries and the
full host IQ/output arrays. A larger chunk count does not bound those arrays or
the transmit-distance workspace.

If a setting fails (including out-of-memory), its error is saved and later
settings still run in fresh processes. A failed reference aborts the comparisons.
The CLI writes a JSON failure report and exits nonzero on missing CUDA, worker
failure, or numerical mismatch. Invalid arguments fail before any worker or file
creation. Reports are replaced atomically; temporary output arrays are removed.

CPU protocol checks:

```bash
.venv/bin/python -m unittest tests.test_benchmark -v
```

## Reported GB10 results

[PR #4](https://github.com/m9h/microbubbles/pull/4), co-authored by Claude Opus 5.5,
reports the following results for the 128-frame, 9-angle larger fixture on an
otherwise idle DGX Spark. These values are transcribed from the PR summary;
raw JSON reports have not been committed or attached there, and this Mac review
did not independently rerun CUDA measurements.

| Chunks | Comparison | Relative L2 error | CuPy live peak | Process RSS | Median time |
| --- | --- | --- | --- | --- | --- |
| 1 | Passed | 1.2e-7 | 1417 MiB | 4.8 GB | 8.6 s |
| 2 | Passed | 1.2e-7 | 710 MiB | 3.8 GB | 9.6 s |
| 4 | Passed | 1.2e-7 | 357 MiB | 3.3 GB | 4.7 s |
| 8 | Passed | 1.2e-7 | 272 MiB | 3.0 GB | 5.6 s |
| 16 | Passed | 1.2e-7 | 272 MiB | 2.9 GB | 6.7 s |

The PR reports 21 passing tests with CUDA opt-ins enabled. Its memory results
support reduced frame-dependent allocations and a remaining workspace floor;
the numbers describe the CuPy pool, not total device memory. Individual timing
samples ranged from 2.2 to 33.6 seconds for one setting, so these medians do not
establish a speedup or justify changing the default chunk count. Unified-memory
migration or clock behavior were suggested explanations, not established causes.

The original JSON reports were not kept; the rerun below replaces them.

## GB10 rerun, 2026-11-04 (archived)

Raw reports: [`benchmarks/gb10-20261104/`](benchmarks/gb10-20261104/). Commit
`70da1bc` (clean tree), DGX Spark GB10, driver 580.178.04 / CUDA 13.0, Python
3.12.12, CuPy 14.2.0, locally built MACH 0.2.1, NumPy 2.5.0. Both documented
fixtures were run three times each, back to back, on an otherwise idle machine:
no other GPU process, no Slurm job, load average below 2. `gpu-samples.csv`
samples SM clock, temperature, power and clock-event reasons once a second for
the whole session. No throttle reason was active in any sample, and the GPU
stayed at 39–49 °C. `nvidia-smi-q.txt` is the full device query with the GPU
UUID redacted.

Median of each run (seconds), with the range over all 15 (small) or 21 (larger)
repetitions of a setting:

| Fixture | Chunks | Comparison | Relative L2 error | CuPy live peak | Process RSS | Run medians | All repetitions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small | 1 | Passed | 0 | 2.8 MiB | 0.42 GB | 0.0008 / 0.0009 / 0.0008 | 0.0008–0.0013 |
| small | 2 | Passed | 0 | 1.4 MiB | 0.42 GB | 0.0013 / 0.0013 / 0.0013 | 0.0012–0.0051 |
| small | 4 | Passed | 0 | 0.7 MiB | 0.42 GB | 0.0022 / 0.0022 / 0.0021 | 0.0019–0.0038 |
| small | 8 | Passed | 0 | 0.4 MiB | 0.42 GB | 0.0038 / 0.0036 / 0.0036 | 0.0034–0.0064 |
| larger | 1 | Passed | 1.2e-7 | 1417.5 MiB | 5.05 GB | 0.228 / 0.238 / 0.226 | 0.225–0.239 |
| larger | 2 | Passed | 1.2e-7 | 710.3 MiB | 3.98 GB | 0.230 / 0.228 / 0.231 | 0.227–0.530 |
| larger | 4 | Passed | 1.2e-7 | 356.8 MiB | 3.44 GB | 0.394 / 0.238 / 0.236 | 0.235–0.597 |
| larger | 8 | Passed | 1.2e-7 | 271.9 MiB | 3.17 GB | 0.724 / 0.507 / 0.511 | 0.372–0.745 |
| larger | 16 | Passed | 1.2e-7 | 271.9 MiB | 3.04 GB | 0.795 / 0.889 / 0.674 | 0.619–0.925 |

What this establishes, for this fixture on this host:

- **CuPy memory results reproduce PR #4.** Numerical error and CuPy live peaks
  match the earlier report to its precision; process RSS differs slightly. The frame-dependent pool
  allocation halves with each doubling of chunks until the 272 MiB workspace
  floor at eight chunks.
- **The PR #4 timings do not reproduce.** Unchunked beamforming of the larger
  fixture takes 0.23 s, with a spread under 6 % across three independent runs.
  That is about 35× faster than the reported 8.6 s median, and no repetition
  came near the reported 2.2–33.6 s range. Contention on the shared machine
  is one possible explanation; this rerun does not establish the cause.
- **Chunking trades time for memory.** Each extra batch adds fixed per-batch
  cost. Two chunks have similar medians; four do in two of three runs; eight and
  sixteen cost 2–4× the unchunked time for a 1.1 GiB live-peak reduction.
  The batch defaults stay as they are.
- Chunked settings vary more from repetition to repetition than unchunked ones
  (up to 2.6× at four chunks). Clocks were unthrottled throughout, and the SM
  clock was sampled only once a second, so this rerun cannot attribute the
  spread.

Still open: CUDA allocations outside the CuPy pool were not profiled, so these
numbers still say nothing about total device-memory savings. No second CUDA
host has been measured.

## Modal L4 baseline, 2026-11-28

[Archived reports](benchmarks/modal-l4-20261128/) cover the same fixture settings on
commit b566cd1. All 13 tests and all nine benchmark cases passed. For 1/2/4/8/16
chunks the larger fixture took 0.889/0.840/0.754/0.806/0.964 s (medians).
Process peak RSS fell from 5.89 to 3.88 GB versus 5.05 to 3.04 GB on GB10
(run 1). CuPy live peaks matched across hosts. The small IQ hashes match;
the larger hashes differ. L4 used locked MACH 0.1.3 and CuPy 14.1.1.

## Transmit-distance budget on Modal L4

[Raw reports and profiles](benchmarks/modal-l4-tx-budget/) compare baseline
`b566cd1` with `9de2059` using the locked CUDA 12 extra. The new 32 MiB
budget applies to estimated distance scratch array payloads. The full arrival
table and frame-dependent buffers have separate lifetimes and sizes.

| Larger fixture chunks | Baseline live MiB | Budgeted live MiB | Baseline median s | Budgeted median s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1417.5 | 1417.5 | 0.889 | 0.751 |
| 2 | 710.3 | 710.3 | 0.840 | 0.800 |
| 4 | 356.8 | 356.8 | 0.754 | 0.897 |
| 8 | 271.9 | 180.0 | 0.806 | 0.861 |
| 16 | 271.9 | 91.6 | 0.964 | 0.936 |

All nine cases passed the reference comparison. The table uses separate L4
benchmark runs. A further paired eight-chunk profile ran both revisions in
fresh workers on the same L4, baseline first, with two warmups and seven timed
calls each. The full complex64 output SHA-256 matched. Median times were
0.740 and 0.874 s. Process peak RSS was 4.08 and 4.01 GB. Device-wide used
memory sampled by nvidia-smi at 100 ms intervals started at 3 MiB and reached
471 and 387 MiB respectively. These samples include the CUDA context and
cached allocations, can miss short peaks, and do not attribute individual
allocations. One paired run does not establish a general throughput change.
