# Technical: 1. Configuration

`dl-core` uses YAML configs with dictionary-shaped component sections. The
generated experiment repository starts from `configs/base.yaml`, while sweep
templates build on top of that base config.

## Composition and references

Keep shared defaults in `configs/base.yaml` and put overrides in
`experiments/`. For example, in a project called `my-exp` this file
inherits the dataset, trainer and components from the generated base.

```yaml
extends: ../configs/base.yaml
presets: [accelerators.cpu]

variables:
  batches: 60

dataset:
  batch_size: 16
  width: ${dataset.height}

trainer:
  my_exp:
    iterations: ${variables.batches}
    validation_frequency: ${max(1, variables.batches // 3)}
```

`extends` accepts a path or list of paths relative to the declaring file.
Each file applies its parents in order, then its selected presets in order,
then its own fields. Mappings merge recursively. Lists, scalars and explicit
nulls replace inherited values. In this example, validation falls every 20
training batches. Keep credentials outside YAML and generated snapshots.

A whole `${...}` reference preserves the value's type. A scalar inside text
becomes part of a string. Use dotted paths, numeric list indices, parentheses,
`+ - * / // %` and `min`, `max`, `ceil`, `floor`, `round`, `ceil_div`,
`exact_div` or `len`. Use spaces around operators to avoid ambiguity with
hyphenated keys. `exact_div` rejects a remainder. Unquoted `1e-4` is numeric.

| When a value becomes available | Examples |
| --- | --- |
| Before dispatch | `seed`, `dataset.classes`, component identities, resources and run name |
| After accelerator setup | `runtime.world_size`, `runtime.device_type`, `runtime.distributed_mode` |
| After preparing a suitable training loader | `runtime.steps_per_epoch`, `runtime.train_dataset_size`, `runtime.batch_size_per_device` |
| With a predictable plan | `runtime.total_iterations`, `runtime.global_batch_size`, `runtime.effective_batch_size`, `runtime.optimizer_steps.classifier` |

Validation reports deferred dependencies. A field must resolve by the time
its owner needs it. For instance, the loader cannot use its own length to
choose `dataset.batch_size`. Use a fixed iteration budget if stream length
is unknown. Supply an explicit scheduler horizon when custom Python steps
make the update count unpredictable. Planned counts can differ from actual
updates after overflow or early stopping.

## Models

Use `dataset.name`, `accelerator.type` and a single registered name under
`trainer`. Each key in `models`, `criterions`, `optimizers`, `schedulers`,
`metric_managers` and `callbacks` identifies one instance. Its `type`
selects a registered implementation. For example, the project model
`resnet_example` is available at `self.models["classifier"]`.

```yaml
models:
  classifier:
    type: resnet_example
    variant: resnet18
    pretrained: false
    num_classes: 2

criterions:
  classification:
    type: project_cross_entropy
```

Use `type: crossentropy` to select the built-in multi-logit criterion.
Keep the semantic class count consistent with ordered `dataset.classes`.
A binary classifier may instead emit a single logit when the objective and
metric preparation support it. In that case `output_dim: 1` describes the
head width and `num_classes: 2` still describes the labels.

## Dataset

The generated project selects a local `BaseWrapper` subclass. The class
defines the layout, reading and transformation of real samples.

```yaml
dataset:
  name: my_exp
  classes: [class0, class1]
  rdir: null
  height: 64
  width: 64
  batch_size: 64
  num_workers: 0
  prefetch_factor: null
  augmentation:
    standard:
      height: 64
      width: 64
```

Changing `rdir` alone is insufficient for a new scaffold. Implement the
reader in `src/datasets/my_exp.py`. Use `dl-smoke --synthetic` for checks
that can run before that work.

### Data and computation contracts

Declare transformed samples on the wrapper class. For the example dataset,
set these class attributes using the helpers from `dl_core.contracts`.

```python
from dl_core.contracts import ClassLabelSpec, ConfigDim, ImageSpec, StringSpec

outputs = {
    "image": ImageSpec(shape=(3, ConfigDim("height"), ConfigDim("width"))),
    "label": ClassLabelSpec(),
    "path": StringSpec(),
}
batch_size_key = "image"
batch_dim = 0
```

Standard collation adds a batch dimension to image and label tensors.
The model receives the prepared batch. Declare `inputs` and `outputs` on
the model and criterion. A tuple of keys such as `("logits", "label")`
checks structure. A mapping to specs can also constrain dtype, rank, shape,
device and bounds. Value scans may be sampled. Use `TensorSpec(shape=())`
for a scalar tensor. Only inputs may use `TensorInput()` to accept a tensor
directly. Return dictionaries even for one result.

Bind a named dimension with `Dim("B")` and reuse it across inputs and
outputs of one invocation. Use `BatchDim()` for the logical sample count
and `ConfigDim("height")` for a component setting. A derived dimension
such as `2 * Dim("B")` requires a known source for `B`. For two views per
sample, select a batch field counting samples, or override the wrapper's
`get_batch_size(batch)` so two views of 32 samples still count as 32.

Synthetic generation needs concrete shapes, dtypes and bounds for labels or
tokens. For coupled fields, define a class method
`generate_synthetic_sample(cls, config, *, index, generator)` returning one
transformed sample. Use the supplied generator for randomness. Custom
collation requires a real-data check. See the [entry points](2_entry_points.md#dl-smoke).

### Tar shards

WebDataset-backed tar wrappers declare shard paths and required grouped members:

```yaml
dataset:
  name: my_tar_dataset
  auto_split: false
  shards:
    train:
      - path: data/train/attack-000.tar
        group: attack
      - path: data/train/real-000.tar
        group: real
  required_extensions: [png, json]
  persistent_workers: true
  batch_size: 32
  webdataset:
    shard_shuffle: 100
    sample_shuffle: 10000
    sample_shuffle_initial: 100
    resampled:
      train: true
      validation: false
      test: false
```

Install this optional path with `deep-learning-core[webdataset]`. WebDataset
groups members by sample key, shuffles shards and samples with bounded buffers,
and splits shards with `split_by_node` and `split_by_worker`. Training can use a
resampled stream with an iteration budget. Validation and test should normally
remain finite. `shard_shuffle`, `sample_shuffle`, `sample_shuffle_initial`,
`resampled`, and `empty_check` may be scalars or split-specific mappings.
`empty_check` defaults to `false`, allowing a rank or worker with no assigned
shards to finish its stream. An epoch with no shared training batches still
fails clearly. Set `empty_check: true` to treat an empty worker stream as an
error. `strict_pairs: false` skips missing-member samples with a warning;
the default raises instead. Transform errors still raise unless a project
wrapper handles them.
`mix_longest` controls whether a finite weighted mix continues after one source
is exhausted and defaults to `true` for non-resampled streams.

Use an iteration budget for unbounded streams, or specify `steps_per_epoch`
to give them a cycle boundary. A shorter training rank may replay its
selection until all ranks have finished a pass. Evaluation uses the available
samples without training replay. Keep evaluation forwards and batch callbacks
free of per-batch collectives when ranks can have different batch counts.
A globally empty evaluation cannot produce metrics.

`dataset.shards` and `shard_patterns` are default conveniences. A project
wrapper can instead override `build_shard_sources(split)` and return entries
with `name`, `weight`, and `shards`. Shards may be strings or dictionaries with
a `path` plus project metadata. Multiple positive-weight sources are mixed with
WebDataset `RandomMix`; zero-weight sources are skipped.

### Indexed plain tar reading

`TarShardWrapper.build_indexed_dataset(data, split)` is an opt-in utility for
concrete wrappers. It accepts the same weighted source structure as streaming,
with local plain tar paths. The `members`, `key`, `path`, `shard_path`, and
source metadata passed to transforms retain their meaning. A storage adapter
must supply local paths and keep them reserved until the reader and workers
have finished. The default `build_dataset()` remains a WebDataset stream.

The index groups regular members by sample key and stores each extension's
offset and size. Sparse members, duplicate extensions within a sample, and
compressed tar files are rejected. Long member names are supported. Optional
`sample_keys` in a shard record limits its eligible keys before sampling.

`indexed_tar.index_dir` defaults to `~/.cache/dl-core/tar-indexes`; `null`
disables disk indexes. Index publication is atomic, and file identity, size,
and modification time determine reuse. `max_open_shards` defaults to eight
handles per process; handles are opened lazily and omitted from pickled state.
Call `dataset.close()` to close handles in the current process.

`dataset.indexed_tar.index_workers` defaults to four and must be a positive
integer. It controls startup indexing separately from DataLoader `num_workers`
and consumer-specific preparation pools. Cache hits load in the parent without
starting workers. Misses use a spawned process pool, with at most twice the
worker count queued; results are merged in input order so source weights,
sample eligibility, and deterministic sampling remain unchanged. With one
worker, a background thread scans sequentially while the parent stays responsive.
Standalone scripts must guard their main entry point when using process workers.

Pool size is reduced using `LOCAL_WORLD_SIZE`. OS file locks under
`index_dir/.locks` enforce the configured simultaneous-build limit across
processes and prevent duplicate builds of the same shard. All ranks sharing
that directory should use the same `index_workers` setting. Different index
directories have independent budgets. With `index_dir: null`, per-user locks
in the system temporary directory coordinate builds without persisting indexes.
Lock files remain in place; the OS releases ownership when a process exits.
On errors or Ctrl-C, queued jobs are cancelled, active workers are asked to
stop, and the pool is joined. Complete published indexes remain reusable.

The wrapper logs start, progress approximately every five seconds, and
completion at INFO level, labeled with the split. Progress includes ready/total
shards, cached/built counts, and elapsed time even while waiting for locks or
slow scans. This startup progress is separate from completed-batch consumption
tracking. Direct `IndexedTarDataset` users may supply `logger` and `index_label`;
`index_stats` records `shards`, `cached`, `built`, per-rank `workers`, and wall-clock
`seconds` for index loading/building and result assembly. Version-1 cache files
are compatible with earlier releases and remain independent of `sample_keys`.

```yaml
dataset:
  num_workers: 8
  indexed_tar:
    index_workers: 4  # 1 for sequential startup scans
    index_dir: ~/.cache/dl-core/tar-indexes
    max_open_shards: 8
```

The wrapper's indexed batch sampler mixes source weights independently of
source size. A finite pass visits each selected sample once, with an optional
`num_samples` cutoff. `replacement: true` requires a positive `num_samples`
budget and allows repeated draws. These sampling options live in
`dataset.indexed_tar`, separately from `webdataset` stream settings. The
built-in sampler targets single-GPU use; custom samplers remain available
through `build_batch_sampler()`.

```python
loader = wrapper.get_split("train")  # Concrete wrapper selected indexed reading
totals = {shard: count for shard, count in loader.dataset.shard_totals.items() if count}
wrapper.reset_shard_progress(totals)
for batch in loader:
    if not batch:
        continue
    train_step(batch)
    wrapper.record_shard_consumption(batch["shard_id"])
    progress = wrapper.get_shard_progress()
```

Enable `dataset.track_shard_progress` to retain `shard_id` after the transform.
Azure adapters use container-relative `source_path` as the default ID; local
shards use their resolved path. A shard record may supply an explicit
`shard_id`. The progress utility also works with streaming when eligible counts
or budgets are supplied externally. `get_shard_progress(shard_id)` returns
`consumed`, `total`, and `fraction`; a `None` total yields a `None` fraction.
Reported fractions cap at one, while consumed counts retain all recorded draws.

Progress records completed training batches, so worker read-ahead does not
advance it. For repeated draws, filtering, or `drop_last`, supply appropriate
finite budgets or eligible counts instead of assuming the raw tar length.
Reset totals explicitly at each pass; never call progress methods from workers.

A bounded read/decode benchmark is available as
`uv run python scripts/benchmark_indexed_tar.py /path/to/shard.tar --samples 256`.
Supply multiple tar paths to measure parallel construction. It compares cold
and warm index loads with `--index-workers 1 4` by default. Use `--index-only`
to skip decoding and DataLoader benchmarks, for example:

```bash
uv run python scripts/benchmark_indexed_tar.py /path/to/shards/*.tar \
  --index-workers 1 4 --index-only
```

It uses one image-decoder thread per worker, warms the same selection for each
configuration, and reports index construction, first-pass time, and steady-pass
throughput for worker counts 0, 1, 2, 4, and 8. It reads the tar without changing
it, stores indexes temporarily, and removes them when finished.

For map-style datasets, automatic validation and test partitions are created
from the raw training records before any configured sampler is applied. This
keeps oversampled identities out of held-out splits. DataLoader workers receive
deterministic seeds that change with the epoch; loading or rebuilding a split
does not reset the process-wide Python, NumPy, or PyTorch random streams.

## Accelerator

Optimization behavior is configured on the accelerator:

```yaml
accelerator:
  type: single_gpu
  mixed_precision: fp16
  gradient_accumulation_steps: 4
  max_grad_norm: 1.0
```

With a uniform batch size, nominal global size is the per-device size times
the world size. Multiply by the accumulation target for nominal effective
size. The actual final batch or accumulation window can be shorter.

## Optimizer

```yaml
optimizers:
  classifier:
    type: adamw
    models: [classifier]
    lr: 0.0001
    weight_decay: 0.01

schedulers:
  decay:
    type: cosine
    optimizer: classifier
    interval: optimizer_step
    T_max: 50
```

Name parameter owners in `models` and, for trainable objectives, `criterions`.
Alternatively provide `param_groups`, each with its own owner lists and
options. Keep ownership disjoint. Each optimizer may override
`gradient_accumulation_steps` and `max_grad_norm` from the accelerator.

The default route uses the criterion's `normalization_weight(inputs)`
when available. Otherwise a mean loss is weighted by logical batch size.
In a custom step, use `self.backward(loss, weight=...)` to supply another
positive denominator, such as the number of valid tokens.
A call to `self.optimizer_step("classifier")` returns true only on a real
update. Gradients are normalized and clipped at update time. Accumulation
and skipped updates do not advance an update-driven scheduler.

Each scheduler binds to an explicit optimizer, a matching instance name
or the sole optimizer. The default `interval` is `optimizer_step`. Other
choices are `iteration`, `epoch`, `validation` with a `monitor`, and
`manual`. Avoid a second scheduler step in project code.

## EMA

EMA is optional. Use model instance keys when selecting weights to track.

```yaml
ema:
  enabled: true
  decay: 0.9999
  eval_with_ema: true
  save_in_checkpoint: true
  models: [classifier]
```

Metric-selected weights use the evaluated parameters in
`models_state_dict["classifier"]`. Legacy full exports with EMA saving
enabled also have `ema_state_dict` and `ema_models_state_dict`. Recovery
captures EMA state separately. See [recovery](#recovery-and-artifacts).

## Trainer

Use `Trainer` for ordinary training. The built-in `standard` trainer uses
the default single-model, single-criterion, single-optimizer route. The
generated project trainer spells out the steps. Override `forward_step`
to route multiple models or compose objectives. Use `train_step` to order
optimizer updates. See the [migration example](../guide/4_migrating_training.md).

```yaml
trainer:
  my_exp:
    iterations: 100
    log_frequency: 10
    validation_frequency: {every: 5, unit: optimizer_steps, optimizer: classifier}
    test_frequency: 0
    checkpoint_frequency: 20
```

Choose exactly one positive integer budget. When replacing an inherited
budget, clear its old field, for example `iterations: null` alongside
`epochs: 3`.

| Budget | Counts |
| --- | --- |
| `iterations` | Completed training batches per rank, including replay |
| `epochs` | Completed shared training cycles |
| `optimizer_steps` | Successful updates of the sole optimizer or the named `reference_optimizer` |

For an optimizer budget, `max_skipped_updates` and
`max_iterations_without_update` guard against stalled progress.
Accumulation can span cycles. At the budget limit `final_accumulation: flush`
finishes partial windows, excluding extra updates to a reference optimizer.
Choose `drop` to discard remaining contributions.

### Scheduling and callbacks

Integer frequencies count iterations, even with an epoch budget. Use
`unit` to select `iterations`, `epochs`, `optimizer_steps`, `validations`,
`tests` or `samples`. Name the optimizer for multi-optimizer schedules.
The first threshold is `start` or `every`. The optional `end` is inclusive.
Use a list to combine intervals. Coincident requests for the same operation
coalesce. Recursive evaluation schedules are invalid.

For validation, test and recovery, `null` disables the operation, `0` requests
the final scheduled call only, and positive intervals include a final call
unless `at_end: false`. Use `skip_baseline_eval: true` to omit the initial test.
Disable or retarget monitors if you disable their evaluation split.

The callback key is its stable state ID. Callbacks run in configuration
order. An optional `frequency` triggers `on_scheduled(self, event)` in
addition to lifecycle hooks. Periodic callbacks default to no extra final
call. Keep collective work on `all_ranks`. Use `main_rank` for a single
writer or `per_rank` for independent local outputs.

```yaml
callbacks:
  refresh_train:
    type: dataset_refresh
    trigger: data_cycle
    refresh_frequency: 1
    splits: [train]
  select_accuracy:
    type: checkpoint
    monitor: validation/accuracy
    mode: max
    save_best_only: true
```

Use `on_data_cycle_start(cycle, logs)` and `on_data_cycle_end(cycle, logs)`
for data selection. The latter reports whether the cycle completed.
`TarShardWrapper.refresh_dataset(split)` invalidates source selection and
progress. Storage adapters own downloaded files. A wrapper can use
`current_epoch` to rotate its shard selection in `build_shard_sources(split)`.

## Metrics

```yaml
metric_managers:
  classification:
    type: generic
    metrics: [accuracy, f1, auroc]
```

The generic manager consumes batch labels and step predictions. Keep
`logits` or `probabilities` in step outputs. A `shared` mapping can bind
custom fields, for example `labels: batch.target`. Metrics consume finalized
state. A custom metric declares bindings, named outputs and
`compute(self, inputs)` returning a dictionary. Keep training, validation
and test observations separate.

Accuracy and F1 can share the classification matrix. F1 defaults to
binary positive-class scoring with two classes and macro averaging with
more. Exact AUROC retains scores and labels for synchronization. For a
binary task, `metrics: {auroc: {bins: 100}}` opts into a histogram
approximation. Record the bin count when comparing results.

Generic classification scores use fractions in [0, 1]. Single-class AUROC
is undefined. A valid sibling metric such as accuracy remains useful.
Monitors observe evaluation IDs once and keep independent state for
checkpoint selection, stopping and scheduling. An invalid observation
cannot improve the best value or count as a valid non-improvement.

A callback can consume the finalized snapshot in
`on_snapshot(self, split, index, evaluation_id, results)`. Each
`MetricResult` carries a value, status, count, reason and evaluation
identity. Check `VALID` before comparing values. `UNDEFINED`, `SKIPPED`
and `NON_FINITE` lack a usable scalar. Investigate `ERROR` as a failure.

For early stopping, choose `mode: min` or `mode: max`. Set `min_delta` in
the metric's own units. A new best observation may be too small a change
to reset patience. With several `metrics`, use `stop_condition: any` or
`all`. An optional `invalid_limit` distinguishes a persistently invalid
monitor from convergence.

Use `min_count` for the minimum sample count per observation and
`min_observations` for the number of valid observations before comparison.
When `relative_delta` and `min_delta` are both set, the larger threshold
applies. Optional `smoothing` weights the newest observation. Checkpoint
selection, early stopping and metric-driven schedulers maintain independent
monitor state.

## Recovery and artifacts

The trainer's `checkpoint_frequency` requests recovery independently of
a callback's metric-selected weights. Top-level settings can control
retention and the delay while waiting for a clean accumulation boundary.

```yaml
recovery:
  keep_last: 2
  max_delay_iterations: 4
  max_delay_seconds: 10
```

Keep at least two generations. Asynchronous writes default on for CPU and
require opt-in with `recovery.asynchronous: true` for CUDA. A request may
include pending gradients. Only a committed generation can support a
restart. Work after the last commit can be lost.

On the first `SIGTERM` with an active recovery manager, the worker requests
urgent capture at the next coordinated iteration boundary. The signal handler
performs no storage or distributed operations on that path. A repeated
`SIGTERM`, `SIGINT` or termination before recovery is available can interrupt
immediately. An integration can install its own deadline-aware handler.
Verify the grace period against actual publication time on the target storage.

Use a fresh name for an independent run. Under the default output root,
look in `artifacts/runs/<name>/` or `artifacts/sweeps/<sweep>/<name>/`.

| Relative path | Purpose |
| --- | --- |
| `config.yaml` | Sanitized source declaration |
| `launch_config.yaml`, `resolved_config.yaml`, `config_sources.json` | Launch inputs, effective settings and provenance |
| `final/run_info.json`, `final/metrics/{summary,history}.json` | Analysis and tracking |
| `final/checkpoints/best.pth` | Selected weights from the first enabled checkpoint callback |
| `final/checkpoints/latest.json` | Recovery pointer |
| `final/checkpoints/recovery_capability_rank_<rank>.json` | Latest setup check per rank, with run and attempt identity, loader settings and reasons |
| `final/checkpoints/recovery_<id>/` | Manifest, shared payload and rank payloads |
| `diagnostics/attempt_<id>/` | Attempt-specific diagnostics when recorded |

Additional checkpoint callbacks use `best_<callback_id>.pth`.
`post_training(checkpoint_path)` receives the result of `select_checkpoint()`.
The default looks for `best.pth`, then a legacy `latest.pth`. Handle
`None` when neither exists, or override selection for your own export.

Ordinary trainer setup checks prepared loaders without creating an iterator.
This is a runtime check. Static config validation cannot verify user transforms.
Each capture checks again, including transient state such as pending lookahead.
The manifest records `capability.strict` across ranks and `capability.ranks` in
rank order. Inspect each report's `loaders` and `reasons` for details. A false
result allows training and saving to continue, but prevents strict restore.
Older manifests may omit these fields. Restore validates the actual rank payloads.

For an explicit restart, set `trainer.<name>.continue_model` to the
`latest.json` pointer or a published `manifest.json` from the same run.
Keep the full generation together. Check the [strict recovery requirements](../guide/4_migrating_training.md#recovery-and-rollback)
before relying on continuation.

With top-level `auto_resume_local: true`, ordinary `Trainer` looks for
published recovery state. A legacy `.pth` file alone cannot restore that
state. To initialize a new run from selected weights, use the
[warm-start example](../guide/4_migrating_training.md#recovery-and-rollback).

On a shared local filesystem, publication uses a lock and atomic pointer
replacement. Preserve `previous.json` and the previous generation for
fallback. Check remote storage behavior with the corresponding integration.

## Diagnostics and profiling

Ordinary runs record events by attempt and global rank by default.
`diagnostics: false` disables both recording and profiling. To keep the
recorder while disabling profiling, set `diagnostics.profile: false`.

```yaml
diagnostics:
  policy: adaptive
  profile:
    mode: adaptive
    initial_steps: 3
    interval: 100
    jitter: 0.2
    critical_paths:
      enabled: true
      distributed: true
      metric_states: true
      backward: true
      criterions: true
```

Adaptive recording can drop routine events under pressure. Inspect reported
gaps. The `blocking` recorder policy can slow training. Adaptive profiling
samples the first steps in each phase, new routes and periodic steps.
`mode: detailed` increases coverage and overhead. Review `execution_graph.html`,
`execution_graph.json` and `performance.json` in the diagnostics tree.
Samples establish observed routes only. Host timings include submission
time for asynchronous work. Set `diagnostics.profile.cuda: true`
to sample CUDA timings on supported hardware. See [offline reports](2_entry_points.md#diagnostics-for-one-training-attempt).

The recorder and profiler share one monotonic timestamp per scope boundary.
The profiler batches up to 4,096 completed host scopes, preserving their
completion order for timing statistics. Reading `Profiler.times`, recording a
collective return or sampled CUDA timing, and closing the profiler all flush
pending statistics. Critical rank events such as collective entry and failure
are published immediately, even if the operation never returns.

Flat tensor dictionaries and resolved key-only contracts use direct checks.
For simple unary and binary operations with known sources, tracing reuses
producer information and caches operator metadata. Structured arguments,
views, mutations and ambiguous inputs use the general tracing logic. These
optimizations leave sampling and contract settings unchanged.

All the settings above are optional. During adaptive profiling, the first
visit to a trainer or metric preparation region can also be traced. A region
is the code between component boundaries within a phase and stage. The
profiler learns which regions produce inputs for enabled consumers. It
follows dependencies upstream through observed component calls, keeps
tracing critical transformations and uses tensor identity for direct calls.
Other observed transformations receive occasional probes and extra coverage
after a producer change. A previously unseen operation may remain unresolved
on its first execution. Setting `critical_paths.enabled: false` disables
automatic promotion. It leaves ordinary sampling and collective recording on.

To override the learned policy, use configured instance names or existing
execution stage labels under `diagnostics.profile.overrides`.

```yaml
diagnostics:
  profile:
    overrides:
      criterions.contrastive: {mode: continuous}
      models.encoder: {mode: direct}
      stages.teacher_update: {mode: continuous}
```

Component selectors use `models`, `criterions`, `optimizers` (backward),
`trainers`, `metric_managers` or `metric_states`. For a consumer, `continuous`
promotes its observed incoming transformations after discovery. `direct`
suppresses promotion through that consumer and `adaptive` leaves it sampled.
Another consumer can still promote a shared region. A stage override applies
within the named stage. A custom metric manager can declare
`critical_inputs = {"logits", "batch.label"}` to select outputs and batch
paths. The generic manager observes its configured state bindings automatically.
These settings do not require new trainer steps or component wrappers.

Global `profile.mode` supports `route` for calls, `direct` for identities,
`adaptive` for learned coverage and `detailed` for continuous inter-component
operations. Model internals are opaque. Unique storage matches are inferred
and can be unavailable for inference tensors. No tensor values are recorded.

### Performance anomalies

Anomaly detection is off by default. It needs the default `adaptive` profiling
mode, and any other mode raises an error when the run starts.

```yaml
diagnostics:
  profile:
    anomalies: true
    cuda: true  # Optional. Adds CUDA timings on supported hardware.
```

Each rank watches its own batch times in training, validation and test. It
compares a batch only with earlier batches from the same phase that have a
similar number of tensor elements and the same number of optimizer updates.
Judging starts after eight such batches. Some batches are never judged. These
are the first three of each phase, the first of every data cycle or
evaluation, the last of a training cycle and any with sampled tracing.

A batch is slow when it takes more than 1.5 times the recent median and is
more than six median absolute deviations above it. Three kinds of alert are
recorded.

| Alert | Rule | What happens |
| --- | --- | --- |
| `repeated` | At least 3 of the last 64 judged batches are slow, and their excess is at least 5% of the total time | Starts an investigation |
| `drift` | Similar batches now take at least 20% longer than the first ones did, and the rise is larger than normal variation | Starts an investigation |
| `spike` | One slow batch takes at least 3 times the recent median | Saves up to 32 recent batch times, without extra detail |

Two comparisons can raise a `drift` alert. Both need a rise of at least 20%.

- The short comparison finds clear shifts quickly. The median of the last 16
  similar batches must exceed that of the first 16 by at least three median
  absolute deviations.
- The long comparison finds smaller lasting shifts in noisy runs. It takes a
  median for every 32 similar batches. The middle of the last three medians
  must exceed the middle of the first three by at least one deviation. More
  batches make these values steadier, so a smaller margin is enough.

The deviation is the larger of two values, one from the first 16 similar
batches and one from up to 32 similar batches just before the last 16. When
batch times vary by up to about 10% (standard deviation), the 20% condition
decides both comparisons. At 20% variation, the short comparison needs a rise
of roughly 40%. The long one can confirm a 30% rise, usually after 64 to 130
slow batches.

An investigation collects extra detail for up to 32 batches. For `repeated`,
it stops at the next similar slow batch and also keeps the closest normal
batch before it. For `drift`, it keeps the next two similar batches. Detail
collection then ends, and eight more batches are recorded as a follow-up.

The detail covers preprocessing, the device transfer call, CPU time, page
faults and context switches of the training thread, and Python garbage
collection. Page faults and context switches need Linux. With `cuda: true`,
watched batches also get CUDA timestamps that are read later without waiting
for the device. This setting also turns on the sampled component timings
described above.

Each rank records at most three investigations and five spikes per attempt.
A new investigation can start 1,000 iterations after the previous one ends.
Alerts beyond these limits are counted by reason but not saved. After a
`repeated` or `drift` alert, the phase raises no alerts for its next 64 judged
batches, and these are not counted.

Batch summaries stay in memory and are written only with an alert. Each
evaluation adds two small records with local batch counts, loader waits and
the time spent finalizing each metric manager. Detection adds no collectives,
never changes settings and never stops a run.

Keep these limits in mind.

- Timing is measured on the host. Slow GPU work appears only when the host
  waits for it.
- CUDA times are intervals on one stream and can include idle gaps.
- Garbage collection is measured for the whole process. The other detail does
  not cover data loader workers.
- Collecting detail can slow the watched batches. In distributed training,
  this can also delay other ranks.
- An alert shows when a slowdown happened. It does not prove the cause.
- When batch times vary a lot, smaller lasting slowdowns are reported late or
  not at all. The long `drift` comparison learns from the first 96 similar
  batches, so it can miss a slowdown that starts within them. Rare false
  alerts are still possible, especially in long runs.
- `Trainer` and its subclasses are covered. Reinforcement learning trainers
  and trainers that replace the standard training or evaluation loop are not.

To measure the added cost on your machine, run the synthetic benchmark from
the `dl-core` checkout. The default run takes about two minutes and trains
nothing.

```bash
uv run python scripts/benchmark_anomalies.py --output anomalies.json
```

Set `--step-ms` to the length of your own training step. The output compares
the same diagnostics with detection on and off, in time per batch and percent.

| Comparison | What it measures | Target |
| --- | --- | --- |
| `noise` | Detection off against itself. The interval should include zero | None |
| `healthy` | Detection on against off, with equal batches | Below 1% |
| `investigation` | Detection on against off, with every 17th batch slower in both. Includes one investigation, averaged over all batches | Below 3% |

`misses` lists every target or check that was not met. A result is `unclear`
when the noise is too large to decide or there are fewer than six pairs of
runs. If a `healthy` row lists investigations, its cost includes them.

The benchmark also checks the alerts against simulated slowdowns. The
scenarios with 20% jitter show how noise affects the alerts. A few of their
runs can raise a false alert or miss the slowdown, so they may appear under
`misses`. Compare a short real run with and without the setting before relying
on the numbers.

See [reading the incident history](2_entry_points.md#reading-the-incident-history)
and the [suggested next measurement](2_entry_points.md#suggested-next-measurement).

## Reproducibility

Generated base configs expose reproducibility at the root level:

```yaml
seed: 2025
deterministic: true
```

`seed` drives trainer setup, deterministic dataset splitting, epoch-specific
DataLoader generators, and any seed values injected into downstream configs.
`deterministic` controls PyTorch deterministic mode during trainer setup.

## Runtime

`runtime.name` is optional. If it is omitted, `dl-core` falls back to the
config filename stem for the run identifier used in artifact naming.

```yaml
runtime:
  # name: my_exp_baseline
  output_dir: artifacts
  log_level: INFO
  tags: []
```

## Sweep Templates

`configs/base_sweep.yaml` defines sweep defaults such as:

- `base_config`
- `fixed`
- `default_grid`
- `tracking`
- `seeds`

User sweep files typically extend the base template and only override `grid`
plus any description or tagging metadata.
