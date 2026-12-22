# Ordinary training implementation status

[Architecture](training-architecture.md) · [Backlog](implementation-backlog.md) · [Protocols](benchmarks.md) · [Migration](../guide/4_migrating_training.md)

**T37 release decision remains open.** The evidence covers offline CPU tests,
local Gloo processes, plus precision and staging checks on one NVIDIA L40S-48Q.
Physical multi-GPU NCCL, multi-node recovery and live service behavior remain unverified.
No target-hardware performance budget has been accepted.

## Package regression results

| Package | Passed | Environment |
|---|---:|---|
| `dl-core` | 1,002 | 993 CPU tests including Gloo and RL regression tests, plus all nine CUDA-only cases on one L40S-48Q |
| `dl-azure` | 208 | Matched core checkout, local SDK and storage doubles |
| `dl-mlflow` | 17 | Matched core checkout and offline tracking |
| `dl-wandb` | 19 | Matched core checkout and offline tracking |

Run `uv run --no-sync python -m pytest -q` in each prepared package
environment. For integration development, put `../dl-core/src` first on
`PYTHONPATH` when testing companions. The final core run partitioned the
suite into four disjoint groups covering the full collection. The CPU
environment used PyTorch 2.14.0+cpu and the GPU environment used 2.10.0+cu128.
The CUDA checks cover precision, asynchronous staging and sampled timing.
Ruff and `uv build --no-sources` passed for all four packages. The wheels
were checked against each source module and bundled template.

## Anomaly detection overhead

The 0.1.19 synthetic CPU benchmark compares adaptive profiling with anomaly
detection on and off. Each pair uses the same workload and diagnostics.
The investigation workload slows every 17th batch in both runs, triggering
one investigation over 150 batches with detection enabled. The table shows
median percentage overhead across pairs, excluding setup and final reports.

| Simulated work per batch | Pairs per comparison | Healthy | With investigation |
|---|---:|---:|---:|
| 0.2 ms | 36 | 4.88% | 5.80% |
| 10 ms | 12 | 0.30% | 0.31% |

Only the 10 ms workload met both targets of under 1% healthy and under 3%
with an investigation. These numbers measure host overhead on one machine.
Measure a representative run before enabling detection across a sweep.

In the separate simulated timing checks with 20% jitter, 494 of 500 healthy
runs had no false alert. The detector passed 497 of 500 periodic slowdown
cases and 490 of 500 sustained drift cases. The median delay for drift was
82 batches. These checks do not measure live multi-GPU performance.

```bash
uv run python scripts/benchmark_anomalies.py --runs 500 --repeats 12 --output /tmp/anomalies.json
```

## Cost of the default diagnostics

This table records the original M1–M6 implementation before compact scope
encoding and adaptive critical path discovery. For the current policy, run
`scripts/benchmark_training_diagnostics.py` for integrated training and
`scripts/benchmark_critical_paths.py` for selective observation.

The [integrated CPU probe](evidence/p01-integrated.json) ran 40 steps per
trial with a real model, separate criterion and ten SGD updates. Each cell
is the median in microseconds per step over eight rotated trials.

| Fixture | Diagnostics disabled | Recorder only | Recorder and adaptive profiling |
|---|---:|---:|---:|
| Tiny | 213.6 | 315.8 | 468.2 |
| Wide | 2,213.9 | 2,373.0 | 2,560.0 |

The median paired increase with defaults was **120.9% on tiny steps and
15.5% on wide steps**. All 64 trials including the unbound control retained
the same loss and update sequence and matched the reference weights bitwise.
The probe excludes initialization, shutdown, data loading, callbacks, metric
computation and communication. These figures cannot predict GPU overhead.
For latency-sensitive runs, compare `diagnostics.profile: false` with
`diagnostics: false` on the intended workload. The first setting retains
the rank history and critical event ring.

## Evidence by protocol

### Critical path follow-up

The follow-up used `8518c71` as the baseline. On the single-threaded
integrated CPU benchmark, median paired overhead on wide steps was 16.1%
before and 14.2% after the change. The recorder alone measured 7.1% and
4.5% respectively. The new profiler detected the one-step producer switch
on all nine repeats of the mixed callback benchmark. Its median step took
400 µs, compared with 695 µs for continuous detail. The earlier adaptive
profiler took 351 µs and missed the switch in all nine repeats.

The synthetic all-critical workload reached 880/880 observed changes
including single-step excursions. It cost 1,046 µs per step on a single
L40S, compared with 833 µs for the earlier region-adaptive prototype that
detected 840/880 changes. When nearly every transformation feeds a critical
consumer, selective tracking can approach the cost of continuous tracing.
Uneven two-rank CPU validation with shared metric states measured 3.5%
median overhead across 24 trials. The middle half ranged from −1.6% to
9.9%. These experiments did not measure multi-GPU communication.

### Original milestone checks

Task IDs identify the implementation areas under review. Each row gives
the scope of the evidence and the owner of the outstanding work. The linked
JSON reports preserve per-repeat data. Test links identify correctness fixtures.

| Protocol and tasks | Backend, precision and data | Observed result | Owner and remaining gate |
|---|---|---|---|
| P01 · T01, T02, T06, T30 | One CPU, FP64, seeded ordinary and alternating SGD | [Original](evidence/p01-original.json) and [context](evidence/p01-context.json) preserve updates and loss sequences. Eight scopes add 33.7–34.2% on tiny batches and 7.0–8.5% on wide batches. [Ranges and interfaces](baseline.md) | Trainer and profiling maintainers should set a budget on representative jobs. |
| P02 · T03–T05 | CPU producer, local writer, 26 events per step including four critical | [Default](evidence/p02-default.json) hybrid producer time 71.89 µs per step (70.08–82.93), zero loss. Under a [100 ms stall](evidence/p02-stall.json), 2,576 of 2,600 dropped from history and 2,545 remained missing after the ring merge. [Blocking](evidence/p02-blocking.json) lost zero in hybrid mode. | Diagnostics maintainers should measure production event rates, drain time and node loss. [Process-kill tests](../../tests/test_diagnostic_recorder.py) cover torn records and wrap. |
| P03 · T04–T06, T12, T16, T18, T22, T26, T29, T30, T35 | Two CPU/Gloo ranks, synthetic calls and uneven data | [Collective tests](../../tests/test_diagnostics_distributed.py) distinguish same-shaped metric keys and group order. [Publication tests](../../tests/test_recovery_store.py) inject missing participants and writer failures with doubles. The [distributed workflow](../../tests/test_distributed_training_workflow.py) publishes from real Gloo ranks. | Distributed runtime maintainers should exercise physical rank loss during publication, timeout and cleanup on NCCL. Native calls outside observation remain unknown. |
| P04 · T09, T10, T14, T19 | One CPU, FP32 random images, eight resolved boundaries | [Seven repeats](evidence/p04-contracts.json) at 32 × 3 × 224 × 224 give medians of 15.78 µs for metadata, 74.50 µs for bounded scans and 10.80 ms for full scans. [Contract](../../tests/test_contracts.py) and [synthetic smoke](../../tests/test_synthetic_smoke.py) fixtures cover semantics. | Contracts maintainers should measure GPU synchronization cost and validate project-specific sample domains. |
| P05 · T07, T08, T11–T14, T17, T33, T36 | CPU, synthetic YAML grids, five trials per size | The [sweep fixture](../../tests/test_sweep_resolution.py) checks 24 independent configs. [Generation and naming](evidence/p05-resolution.json) took 0.336, 0.323 and 0.429 ms per row for 24, 240 and 2,400 rows. Median traced Python peaks in separate runs were 0.400, 3.448 and 33.772 MiB. | Configuration maintainers should include full component preflight, disk access and dispatch in end-to-end measurements. |
| P06 · T30, T31 | CPU eager FP32, 120 steps on 8 × 8 and 512 × 512 tensors. Separate L40S timing check. | [Lineage](evidence/p06-lineage.json) detected 240/600 direct, 255/600 adaptive and 600/600 detailed edges. Adaptive missed 37/68 changes. No false edges or retained tensors observed. Adaptive overhead was 217.34% and 3.26% respectively. [CUDA event pairs](../../tests/test_execution_graph.py) bracketed 2.853 ms on a non-default stream. | Profiling maintainers should measure rare paths and multiple streams on real jobs. Treat sampled coverage as partial. |
| P07 · T01, T06, T11, T15–T17, T19 | CPU FP64 reference, FP32 weighted batches, two-rank Gloo, single CUDA device | [Named optimization](../../tests/test_named_optimization.py) checks flush versus drop, partial windows and overflow. [Alternating reference](baseline.md) gives 10 discriminator updates and one generator update in 40 iterations. | Accelerator maintainers should verify synchronization counts and overflow across physical GPUs. Reject unsupported parameter overlap. |
| P08 · T18, T24, T27 | CPU event replay, five repeats of 5,000 steps | [Collection and acknowledgement](evidence/p08-scheduling.json) with 1, 10 and 100 active schedules took 0.85, 6.55 and 72.79 µs per step. Inactive epoch schedules took 0.31 µs at each size, versus 0.22 µs with none registered. | Scheduling maintainers should check callback bodies and rank agreement under device stalls. |
| P09 · T20–T23 | CPU/Gloo, FP32 scores and int64 reductions, skew and empty rank zero | 27 fixtures each on [four ranks](evidence/p09-metrics.json) and [eight ranks](evidence/p09-eight-ranks.json). With four exact managers at 8,192 samples, median slowest-rank times for separate and combined synchronization were 29.23 / 17.56 ms on four ranks and 49.56 / 24.10 ms on eight. At 131,072 samples the respective pairs were 128.60 / 94.20 ms and 152.20 / 99.10 ms. Snapshot reuse added zero collectives. | Metrics maintainers should repeat on target GPUs before enabling cross-manager packing. |
| P10 · T23, T24, T34 | CPU event sequences, local files and offline tracker doubles | [Monitor tests](../../tests/test_callback_monitoring.py) cover independent decisions. [Five paired trials](evidence/p10-monitoring.json) wrote eight rows totaling 584 bytes for each tracked replay, with a median JSON cost of 2.00 µs per row excluding I/O. The replay took 854 µs with tracking and 328 µs without. | Callback and tracking maintainers should verify live retry and identity behavior. |
| P11 · T25–T27, T29, T35 | One to eight Gloo ranks, FP32, ordered map-style loaders and local files | [Worker replay](benchmarks.md#worker-replay) matched data across two restarts. [State](../../tests/test_recovery_state.py) and [store](../../tests/test_recovery_store.py) tests cover pending gradients, next inputs, urgent capture, stale writes, interruption and corruption fallback. | Native DDP at four and eight ranks showed small numerical differences after updates even with zero workers. Physical multi-GPU kills and remote preemption remain unverified. |
| P12 · T28, T29, T35 | One CPU or one L40S-48Q, synthetic state with two accumulation windows | [Staging measurements](#staging-measurements) show shorter request pauses with pinned copies. End-to-end publication still depends on storage. | Recovery maintainers should measure independent scalers, representative workloads, concurrent ranks, memory headroom and remote storage before changing CUDA defaults. |
| P13 · T13, T19, T32–T36 | CPU, generated projects, synthetic and local fixture data, offline services | [Six consumer checks](../../tests/test_training_workflows.py) exercise two losses, alternating updates, smoke, recovery and migration. The legacy fixture checks grouped artifact discovery and tracker identity. | Scaffold and integration maintainers should measure time and edits to first smoke, verify released package combinations and compare real historical artifacts. |

## Integration checks

- The [fresh-process recovery benchmark](../../scripts/benchmark_training_recovery.py)
  used two 1,024 × 1,024 linear layers, independent AdamW optimizers and
  StepLR schedules. One accumulated four contributions and the other three
  at half the cadence. A two-rank reference ran through iteration 36. Three
  new rank pairs ran the same trajectory with restarts at 15 and 21.
  State hashes matched on both ranks at 15, 21, 24 and 36, including
  gradients, optimizer moments, EMA, RNG, schedules and the next batch where
  applicable. The final update counts were 9 and 6. Both requests captured
  immediately with pending gradients. The interruptions were controlled.
- The [two-rank Gloo test](../../tests/test_distributed_training_workflow.py)
  runs the public trainer with distinct pending gradients on each rank.
  It reconstructs process groups within the same test processes and compares
  the resumed trajectory with uninterrupted execution and analytical SGD.
  Validation processes 1 and 0 samples. Testing processes 2 and 1 samples
  with global accuracy 2/3 and AUROC 0.75.
- Temporary copies of `smoke_local_local`, `smoke_local_mlflow`,
  `smoke_local_wandb` and `smoke_azure_azure_mlflow` passed static validation
  with the new package sources. Undeclared legacy routes remained deferred.
- Fresh CPU scaffolds with Azure, MLflow and W&B individually passed
  validation of the inherited debug config, synthetic smoke and a two-row
  sweep preview. These checks used matching source paths and Torchvision
  from the core environment. No remote credentials or services were required.
- An isolated Python 3.11 installation of all four wheels and the CPU
  Torchvision build passed `uv pip check` with 151 packages. MLflow and
  MLflow Skinny both resolved to 2.22.5. Base, Azure with MLflow, and Azure
  with W&B scaffolds passed the same three checks from this installation.
  The installed `dl-core describe criterion project_cross_entropy --json`
  reported the expected `logits`, `label` and `loss` keys.

## Correctness criteria

- Compare decisions, keys, sample IDs, update counts and schedules exactly.
  P01 maximum absolute and relative parameter errors were zero. Signed zero
  differed at 40 wide generator entries, so that group lacked byte equality.
- P07 CPU scalar references use relative tolerance `1e-6` and absolute
  tolerance `1e-12`. Against a CPU FP32 reference, the single-GPU test
  reported absolute errors of 0, `2.35e-5` and `1.72e-4` for FP32, FP16
  and BF16 respectively. Its limits are `1e-7`, `1e-4` and `1e-3`.
  Injected FP16 overflow reduced the scale from 32 to 16 without changing
  weights or advancing the EMA or scheduler. The test prints these errors
  with `pytest -s tests/test_named_optimization.py -k single_gpu_weighted_precision`.
- P09 accepts absolute error up to `1e-12` against each
  mode's reference. Observed maxima were `5.56e-17` absolute and `1.13e-16`
  relative, rounded up. Missing outputs must agree exactly.
- P11 checks exact next-batch and RNG values on the deterministic fixtures.
  P12 requires byte equality of tensors and exact metadata both at reload and
  after 48 further synthetic updates. These checks establish no numerical
  tolerance for general mixed-precision or distributed training.

## Staging measurements

Medians of five rotated repeats in milliseconds at capture 15. Each cell
shows **request pause / elapsed time to publication**. The latter includes
48 synthetic updates before the common commit point. Both CUDA runs used
FP16 batch products with FP32 moments, batch size 64 and width 2,048 in this
table. Pending tensors required 128 MiB of pinned storage.

| Backend and storage | Synchronous | Protected copy | Warmed writer |
|---|---:|---:|---:|
| [CPU FP32, width 64, local disk](evidence/p12-cpu.json) | 29.68 / 77.24 | 1.43 / 61.04 | 0.78 / 52.62 |
| [CUDA, memory-backed filesystem](evidence/p12-cuda-tmpfs.json) | 236.91 / 374.44 | 6.03 / 396.13 | 5.45 / 409.77 |
| [CUDA, shared local disk](evidence/p12-cuda-disk.json) | 4,942.12 / 5,260.78 | 6.15 / 4,910.86 | 5.43 / 5,957.73 |

Each CUDA report covers 60 measured publications across widths 1,024 and
2,048 and captures 12 and 15. All passed both equality checks. GPU clone
and chunk comparisons measure transfer only. The earlier disk probe ran
under I/O contention and omits peak RSS and the CPU transfer control.
The CPU suite skipped five CUDA-only staging checks. The CUDA environment
passed all 15 staging checks. The memory-backed run provides no evidence
of durable storage.

## Reproducing the measurements

Use prepared environments from the package root. Reports record working
tree measurements during development from base `40a8429`. Shared host load
varied. Source hashes where present help identify the measured code.
The CPU and CUDA environments used different library builds as recorded in
their reports. Compare ranges before drawing performance conclusions.

See [baseline replay](baseline.md#reproduce-the-comparison) for both P01
inputs. The [P04 probe](evidence/p04_contracts.py) now emits JSON to stdout.
For P02 pressure, append `--steps 100 --block-size 16 --queue-size 1 --ring-size 32 --stall-ms 100 --random-bytes 8`
and add `--policy blocking` for the lossless hybrid control.

```bash
uv run --offline --no-sync python scripts/benchmark_training_diagnostics.py
uv run --offline --no-sync python scripts/benchmark_recorder.py
uv run --offline --no-sync python readme/design/evidence/p04_contracts.py
uv run --offline --no-sync python scripts/benchmark_config_resolution.py --repeats 5
uv run --offline --no-sync python scripts/benchmark_execution_graph.py
uv run --offline --no-sync python scripts/benchmark_scheduling.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 150s uv run --offline --no-sync python scripts/benchmark_metric_sync.py --ranks 4 --histogram
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 250s uv run --offline --no-sync python scripts/benchmark_metric_sync.py --ranks 8 --histogram
uv run --offline --no-sync python scripts/benchmark_monitoring.py
uv run --offline --no-sync python scripts/benchmark_training_recovery.py --output /tmp/p11-gloo.json
uv run --offline --no-sync python scripts/benchmark_checkpoint_staging.py
```

In a prepared CUDA environment, append `--device cuda --widths 1024 2048`
to the staging command. Add `--directory /dev/shm` for the memory-backed
case. The Gloo benchmark starts local rank processes.

## Compatibility and rollback

The companion regression runs used `dl-core` 0.1.17, `dl-azure` 0.0.31,
`dl-mlflow` 0.0.17 and `dl-wandb` 0.0.18. New scaffolds require `dl-core`
0.1.19 and keep the same companion minimums. Worker replay is available
from 0.1.18 and opt-in anomaly detection from 0.1.19.
Verify installation from the target
index before using them in a deployed project. Use one tracking backend per
project. Offline storage and tracking doubles cover API behavior only.

1. Before migrating, keep the original source revisions and lockfiles for
   the consumer and all installed packages. Preserve configs, tracker IDs,
   metric histories and complete checkpoint directories. Use a fresh run
   directory for the [migration checks](../guide/4_migrating_training.md).
2. To roll back, stop new writes, preserve the new run separately and restore
   the matched old sources, environment and configuration. Recheck model
   keys, metric units, callback identity and split selection.
3. Resume with a checkpoint written by that stack. Keep `latest.json`, its
   referenced manifests and all rank files together for the newer stack.
   Legacy main-rank weights cannot establish strict distributed continuity.
   Start a fresh history when importing weights alone.
