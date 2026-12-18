# Ordinary training benchmark plan

[Architecture](training-architecture.md) · [Implementation backlog](implementation-backlog.md)

These protocols define the evidence to collect for the training architecture.
The measurements below came from temporary design probes. See the
[verification matrix](implementation-status.md) for the implementation
benchmarks, reproducible commands and remaining release gates.

## Measurement contract

- Record commit, command, seed, resolved config, data generator, hardware,
  CPU thread settings, software versions, device topology, backend, precision,
  worker count, storage type and available capacity. Preserve raw per-repeat
  numbers, input sizes, error counts and failure traces with a run identifier.
- Compare the same seeded workload against an uninstrumented or uninterrupted
  reference. Include a tiny latency-sensitive fixture and a representative
  workload. Separate setup, warmup, steady state and drain. Rotate strategy
  order, use at least five measured repeats for initial timings and increase
  repetitions when variation obscures a decision. Show medians and ranges.
  Estimate tail percentiles from enough individual events and report count.
- For distributed timings report the slowest rank as well as the distribution.
  Synchronize at measurement boundaries, avoiding synchronization in the hot
  path being measured. Report CPU submission separately from device completion.
  Include disabled-feature overhead. Use timeouts for intentional stalls,
  kill only designated test workers and verify cleanup.
- Report wall-clock overhead as `100 * (measured - baseline) / baseline`
  for a matched workload. Also report absolute time per step, throughput,
  high-water memory, bytes written and total recovery time where relevant.
  Distinguish dedicated buffers from process RSS and CUDA allocated from reserved
  memory. Include cold allocation cost and cached versus uncached I/O.
- Each protocol needs expected outputs and a failing control. Exact fields
  include counters, keys, sample identities and control decisions. Use bitwise
  comparison for deterministic snapshot contents. For floating results report
  maximum absolute and relative error by tensor group. Set tolerances before
  the performance run using a justified reference for each precision.
  Record a numerical match separately from bitwise identity.
- Establish performance thresholds with T01 on target hardware. Record the
  accepted budget and evidence before promoting a default. Regressions beyond
  measurement noise require an explanation, a fix or a documented opt-in.
  Do not turn prototype timings into universal pass thresholds.

| Environment | What it can establish |
|---|---|
| CPU, one process | Contract, config, scheduling, storage logic and reference arithmetic |
| CPU/Gloo, 2, 4 and 8 ranks | Coordination, uneven evaluation, rank-local state and injected failures |
| One CUDA device | GPU memory and transfer behavior, AMP and event ordering |
| Multiple CUDA processes sharing one GPU | Selected rank logic under CUDA with resource contention |
| Physical multi-GPU NCCL, initially 2 then 4 or 8 | Real DDP synchronization, topology effects, rank performance and recovery |
| Remote multi-node and object storage | Preemption, node loss, remote publication and retrieval guarantees |

Run hardware-specific gates in the corresponding environment. Label missing
coverage explicitly. Use offline storage and tracking doubles in routine tests.

## Protocols

### P01. Trainer baseline and execution context

Compare no context, inactive listeners, eight nested component scopes and
enabled logging. Measure setup and per-step latency, allocation rate and
throughput over a fixed batch stream. Include exceptions, nested calls and
an asynchronous handoff. Match the original component sequence, updates and
outputs with diagnostics disabled. Check scope restoration and isolation of
two runs in one process.

### P02. Recorder pressure, storage and kill recovery

Compare disabled recording, asynchronous history, memory mapping alone and
the hybrid recorder. Vary event rate, ring size, queue policy, block size,
compressibility and a stalled disk. Measure producer time, queue high-water
mark, dropped sequence ranges, disk bytes, compression ratio and drain time.
Include 26 events per iteration and four critical entries as one fixture.

Kill a designated rank during a blocking call, a partial record and ring
wrap. Compare the last externally witnessed sequence with the last intact
published entry. Count lost, overwritten, corrupt and explicitly dropped
records separately. A torn entry must never decode as a complete event.
Check a live hang without relying on teardown. Keep node loss a separate test.

For 100,000 iterations on eight GPUs, 26 records per iteration at 32 bytes
would occupy 665,600,000 bytes before compression and metadata. A 16,384 × 64
byte critical ring adds about 1 MiB per rank plus headers and a spare slot.
Use measured bytes per event to replace the estimate for real workloads.

### P03. Distributed divergence and liveness

Use known call sites to inject an out-of-order collective, same-shaped
different metric names, wrong group, skipped call, slow rank, local exception,
main-only metric error and killed worker. Include unequal validation lengths
with zero local samples as a valid control. Verify the earliest identifiable
divergence, peer status, last completed and entered operations, group and
sequence. Unknown native calls must appear as coverage gaps. Count additional
collectives and check every healthy rank reaches the same terminal decision
or bounded timeout. Test a rank missing during checkpoint publication.

### P04. Contracts, batch size and synthetic inputs

Compare required keys, type checks, metadata, derived dimensions and value
scans separately on small and large tensors at eight component boundaries.
Exercise tensor inputs and singleton dictionaries, renamed keys, masks,
2B, odd spatial dimensions, exact division, unbound symbols, explicit
overrides and variable-length sequences. Assert errors point to the consumer.

For two-view batches of 32 and 7 with mean losses 1 and 3, expect
`(32 + 21) / 39 = 1.358974…`. Counting views incorrectly produces 2.
Verify separate token and mask weights. Check reproducible synthetic samples
with valid domains, a coupled-field override and a wrapper whose constructor
would fail if touched. Missing metadata must not trigger real-data fallback.

### P05. Configuration, preflight and sweeps

Compare run, smoke, static validation, preview, dry run and launch inputs.
Use a matrix of 3 encoder widths × 2 image sizes × 2 learning rates × 2 seeds.
Assert 24 independent configurations with resolved input dimensions, correct
names and no drift on resume after editing a preset. Include cycles through
files, expressions and generated loader attributes, duplicate names, bad
arithmetic, injection attempts and deferred values in dispatch fields. Measure
cold parse, per-combination resolution time and memory as grid size grows.
No dataset I/O in static checks. No preview writes.

### P06. Profiling and tensor lineage

Build a hand-labeled tensor handoff fixture. Cover calls repeated in the same
order with different producers, slicing, detach, concatenation, arithmetic,
mutations, object-ID reuse and aliased outputs. Compare route only, continuous
producer fingerprinting, adaptive extended capture and continuous detailed
capture. Report true/false edges, missed changes, unknowns, detection delay,
graph size, retained tensors, step overhead and peak memory. Check inclusive
versus exclusive CPU and sampled CUDA times against timed injected delays.
A sampled miss must not appear as a verified unchanged path.

Use `uv run python scripts/benchmark_critical_paths.py` to repeat the mixed
workload. Add `--device cuda` for a CUDA environment. A producer switches
for one step inside a previously stable transformation feeding a criterion.
An unrelated callback consumes a longer chain of transformations. Check the
switch count and timing against continuous detail and recorder-only mode.
The probe verifies output equality and rejects incorrect attributions.
Run `tests/test_critical_paths.py` for the reverse dependency walk, explicit
overrides, live operands, accumulated metric windows and offline comparison.

### P07. Optimizers, budgets and precision

Compare deterministic updates to an independent reference with equivalent
weighted batches. With 10 iterations and accumulation 4, flush yields three
updates and drop yields two. Check gradients, clipping, EMA and scheduler
counts. Inject an AMP overflow and verify the successful-update budget waits.

For alternating updates use discriminator accumulation 4, one generator
contribution every five successful discriminator updates and generator
accumulation 2. At 40 iterations without skips expect 10 discriminator
updates and one generator update. Include an optimizer unused on the last
iteration. Test shared parameters, coordinated backward and unsupported
overlap. On physical GPUs count actual synchronization operations and
compare DDP against an equivalent globally weighted reference.

### P08. Scheduling and callback semantics

Replay fixed event traces including repeated counts, crossed thresholds,
list overlap, delayed recovery, epoch boundaries and coincident final calls.
A generator update count held at two across iterations must trigger an
every-two schedule only once. Delay a checkpoint from 1000 to 1002 and verify
the next remains 2000. Resume immediately before and after a trigger.
Compare dispatch cost for 1, 10 and 100 schedules, including inactive units.
Validate scope, rank agreement and no duplicate logs or evaluations.

### P09. Shared metrics and uneven evaluation

Test 1 and 4 managers with reductions alone and mixed exact AUROC gathers.
Use 4 and 8 ranks, 8,192 and 131,072 observations, skewed partitions, empty
rank zero, non-divisible final batches and a globally empty control. Record
local update time, host transfers, collective count, bytes, peak memory,
finalization time and slowest rank. Compare separate manager packing and
cross-manager packing against an independent concatenated reference, including
class ties and missing classes. Distinguish exact and histogram modes.
Count repeated finalization calls across plots, summaries and logging.

### P10. Monitoring and tracking

Feed improving, plateauing, missing, non-finite and partially valid sequences
to independent checkpoint, early-stop and LR monitors. Include duplicate
evaluation IDs, min/max, optional policies, mismatched callback order after
restore and a failed root-only finalizer. Verify expected selected weights,
patience, invalid streak, null summary, LR and termination reason per event.
Count snapshots, external writes and serialization cost with offline doubles.
A log-only event cannot advance validation patience.

### P11. Recovery equivalence and failure injection

Compare A waiting for clean boundaries, B preserving rank-local gradients,
C averaging pending gradients, D replaying from a clean anchor and the
adaptive A/B policy. Use two 1024 × 1024 linear layers, AdamW with separate
schedulers, 32 examples per rank, contributions every batch with target 4
and every second batch with target 3. Both are clean at 12 and 24.
Request at 15 and 21 and continue to 36. Charge replay for the retained
anchor plus its marker. Report delay in useful iterations separately from
time blocked saving. Compare at each actual recovery position and at common
later iterations. A later clean save cannot recover an earlier failed request.

Restart in fresh processes. Verify identities, parameters, moments, pending
gradients and missing gradients, RNG, next batches, scaler, callbacks, EMA,
scheduler, metrics, schedules and cursors. Add real loader, prefetch, random
augmentation, streaming and topology-change cases. Compare fresh and warmed
distributed controls. Kill at snapshot, rank write, manifest and pointer
publication. Corrupt a file and verify fallback. Exercise graceful termination
and preemption without assuming a dead rank can save state.

### P12. Asynchronous writer safety and performance

Use P11's two accumulation windows on one GPU with mixed precision, separate
scalers, batch 64 and widths 1024 and 2048. Capture at iteration 15 and run
48 more iterations. Include a clean capture at 12. Rotate synchronous, CPU copy,
GPU clone with pinned transfer, GPU clone with two 1 MiB chunks and event-
protected pinned transfer. Include preallocation separately. Check source and
destination ownership on multiple CUDA streams. Test a deliberately delayed
writer, live mutable tensors as a negative control, overlapping requests,
writer failure, OOM fallback and process shutdown. Compare each captured
state and continuation with an uninterrupted reference.

Measure request pause, matched extra training time, throughput until commit,
time to recoverable publication, flush and queue latency, host buffers, peak
RSS, allocated/reserved VRAM, bytes and cold/warm reload time. Repeat with
larger models, several physical GPUs, concurrent writers and slow remote
storage. Bound in-flight generations and prove that a failed publication
cannot replace the last valid generation.

### P13. Scaffold, migration and integrations

Generate a clean core-only consumer and supported companion combinations.
Verify init, in-place composition, guidance refresh preview, component
creation, static validation, synthetic smoke, real fixture smoke, named run
and sweep preview. Exercise classification, regression, segmentation,
contrastive views, sequences, adaptive computation, teacher–student and GAN
paths across fixtures. Test project instructions against an inline loss and
a genuine departure requiring discussion. Migrate an old project and verify
metric units, named components, existing analysis roots and tracker identity.
Measure time to first successful synthetic smoke and count manual edits
(required target zero). Run normal package regression suites including
existing shared-code consumers. No new RL implementation is required.

## Exploratory evidence

Historical probes used disposable fixtures. Raw files were removed after
the sessions. Values are approximate and guide prioritization. Missing data
must be measured in the permanent harness. No native multi-GPU NCCL,
multi-node or Azure performance is established here.

### CPU observability and metrics

| Probe | Observation | Implication |
|---|---|---|
| P01 | Eight context scopes about 4.27 µs versus 7.64 µs for empty callback dispatch | Keep context small and avoid per-scope callback fanout. |
| P02 | 26 events about 9.9 µs with async history, 13.3 µs with four additional critical records | Recheck cost with actual serialization and realistic event rates. |
| P02 | Retained critical history recovered in 40 randomized kills and 3 two-rank Gloo waits. 15 interrupted records were rejected. | Exercise torn writes and ring retention independently of disk durability. |
| P04 | Eight boundaries about 0.63–0.66 µs for keys, 1.3 µs for types and 7.98 µs for metadata. Three derived checks added about 0.26–0.31 µs. Repeated large image scans reached 29.47 ms. | Keep exhaustive value scans off the normal path unless required. |
| P06 | Direct tracking found 6/13 handoffs, extended tracing 13/13. In a separate changed-flow fixture, routes detected 4/12, continuous fingerprints 8/12 and continuous extended tracking 12/12. | Recheck adaptive recall separately. Continuous tracing cost about 48% on the tiny workload and about 5% on the larger one. |
| P09 | Four mixed managers with 8,192 observations, four Gloo ranks, 28.94 ms per-manager versus 15.54 ms combined. Eight ranks about 43.00 versus 20.63 ms. Gains narrowed at larger sizes. | Keep the coordinator reusable. Retest before optimizing across managers. |

### Recovery at iteration 15

Medians of five measured repeats after warmup. Save times include local
synchronous writes and flushes. Load times use cached files and exclude
process startup. Storage latency varied. The anchor and subsequent marker
are included for replay. Each clean-boundary save waited nine more iterations.

| Strategy | 8 CPU ranks save / load | 8 ranks MiB | 4 CUDA ranks save / load | 4 ranks MiB |
|---|---|---:|---|---:|
| A. Clean boundary | 1,192 / 17.2 ms | 24.1 | 1,184 / 28.2 ms | 24.1 |
| B. Rank-local gradients | 3,069 / 26.1 ms | 88.1 | 2,399 / 41.5 ms | 56.1 |
| C. Averaged gradients | 1,344 / 26.6 ms | 32.1 | 1,348 / 35.4 ms | 32.1 |
| D. Replay | 577 / 42.6 ms | 24.1 | 1,201 / 46.9 ms | 24.1 |

The CUDA processes shared **one L40S** through Gloo. NCCL initialization
failed on the available host. A, B and D matched the immediate reference
at their respective restore points across the five repeats. C changed
rank-local gradients. The four shared-GPU ranks matched at iteration 36 for
all strategies in this fixture. Eight fresh CPU ranks showed final maximum
parameter differences up to 7.45 × 10⁻⁹ even with exact captured state.
A warmed control matched exactly for A, B and D. The cause of fresh-process
differences remains unresolved.

On four CPU ranks, changing the request to iteration 21 increased replay from
three to nine iterations and median recovery from 30.1 to 134.5 ms. Longer replay
crossed optimizer updates and lost immediate exactness. B restored exactly in
18.0 ms at iteration 21. This supports bounded deferral with rank-local fallback.

### Writer comparison on one L40S

Five repeats per size and strategy, one checkpoint per 48-iteration comparison.
The 128 MiB runs took a median 116.7 ms for the 48 iterations without a save.
Δ train is the median matched increase, including the request. Completion
includes file flush, replacement and directory flush. The local filesystem
was nearly full and timings were variable. Buffer capacity excludes allocator
caches and serialization overhead. The chunked prototype used streamed
framing. Reusable pool setup is excluded from request timing.

| Strategy | 32 MiB Δ train | 128 MiB pause | 128 MiB Δ train | 128 MiB commit | 128 MiB load | Extra peak VRAM / host staging |
|---|---:|---:|---:|---:|---:|---|
| Synchronous | 1,068.7 ms | 3,647.4 ms | 3,673.2 ms | 3,647 ms | 104.3 ms | ~0 / no dedicated pool |
| Independent CPU copy | 16.8 ms | 86.0 ms | 93.4 ms | 3,964 ms | 79.2 ms | ~0 / 128 MiB |
| GPU clone and pinned copy | 9.0 ms | 1.04 ms | 8.5 ms | 4,049 ms | 102.0 ms | 128 / 128 MiB |
| GPU clone and chunking | 21.8 ms | 1.04 ms | 33.6 ms | 3,960 ms | 107.5 ms | 128 / 2 MiB |
| Event-protected pinned copy | 6.2 ms | 1.12 ms | 17.1 ms | 3,884 ms | 103.9 ms | ~0 / 128 MiB |

All 50 main snapshots matched immediately and after continued computation in
fresh components on the same GPU. Five additional clean-boundary saves passed.
Delaying the writer until all 48 iterations finished produced eight successful
protected restores and two failures using live tensors. Ten injected file
flush errors preserved the previous file. These tests covered synthetic
weights, optimizer moments, counters, pending gradients, schedulers, scalers,
RNG and a metric accumulator. They did not verify distributed publication,
worker-prefetch restoration, or object-store failure semantics.

### Worker replay

The [measurements](evidence/worker-replay.json) cover Linux CPU loaders and
fresh Gloo processes on local storage. The loader trial compared the hashes
of all 128 batches of 16 shuffled rows against a separately reconstructed
iterator, with Python, NumPy, Torch and private random draws. All 4,480 batch
comparisons matched across five seeds and seven loader configurations.

Median time in milliseconds from iterator creation through the first batch
after skipping the indicated number of batches includes hashing skipped
batches. This small synthetic workload favors zero workers.

| Workers | Prefetch | Skip 1 | Skip 64 | Skip 127 |
|---:|---:|---:|---:|---:|
| 0 | — | 0.7 | 21.5 | 42.2 |
| 1 | 2 | 36.3 | 117.0 | 194.6 |
| 2 | 1 | 51.8 | 145.2 | 234.3 |
| 2 | 2 | 50.9 | 129.1 | 210.9 |
| 2 | 4 | 46.8 | 106.5 | 157.3 |
| 4 | 2 | 49.7 | 121.1 | 168.7 |
| 8 | 2 | 69.2 | 140.7 | 195.6 |

The full trainer trial interrupted at steps 15 and 21, resumed twice and
finished at 36. Each row below is one trial with the slowest rank's time
through the next batch after cycle setup began. Load time is separate.
All ranks matched input history, next batch, pending gradients, RNG, counters,
metrics and schedules. The final column measures rank 0 parameters after
continued training. Explicit reduction uses the trainer's existing
`find_unused_parameters: true` route.

| Ranks | Workers per rank | Reduction | Step 15 ms | Step 21 ms | Max absolute error |
|---:|---:|---|---:|---:|---:|
| 2 | 0 | Native | 13 | 15 | 0 |
| 2 | 1 | Native | 126 | 164 | 0 |
| 2 | 2 | Native | 110 | 143 | 0 |
| 2 | 4 | Native | 123 | 131 | 0 |
| 2 | 8 | Native | 175 | 176 | 0 |
| 4 | 0 | Native | 37 | 27 | 1.86e-9 |
| 4 | 2 | Native | 123 | 154 | 1.86e-9 |
| 4 | 2 | Explicit | 130 | 143 | 0 |
| 8 | 0 | Native | 45 | 52 | 1.86e-9 |
| 8 | 2 | Native | 199 | 223 | 3.73e-9 |
| 8 | 2 | Explicit | 227 | 231 | 0 |

At four and eight ranks the native DDP trial first differed at step 21
in parameter and AdamW hashes, including the zero-worker controls. Explicit
reduction matched bitwise. This comparison isolates the reduction path but
does not establish a specific internal cause. Two workers added 640 bytes
to the two-rank step-15 payload. One-rank trials also matched with both
`fork` and `spawn`. The latter took about 2.7–2.8 seconds to the next batch.
Timings vary with process startup, concurrent load and storage. These trials
do not measure physical multi-GPU recovery or hard rank kills.

Run the following commands from the package root on Linux. Vary `--ranks`,
`--workers` and `--prefetch-factor` to reproduce the other rows. The trainer
benchmark saves mismatches before failing its bitwise assertion.

```bash
uv run python scripts/benchmark_worker_replay.py --repeats 5 --output loader.json
uv run python scripts/benchmark_training_recovery.py --start-method fork --ranks 2 --workers 2 --output native.json
uv run python scripts/benchmark_training_recovery.py --start-method fork --ranks 4 --workers 2 --find-unused-parameters --output explicit.json
```
