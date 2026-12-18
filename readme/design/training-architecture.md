# Architecture for ordinary training

**Design v1 · Target architecture · Baseline 0.1.16**

This document records the design for dataset-driven training in `dl-core`.
Examples illustrate design intent. Use the [current guides](../README.md)
for the source checkout and the [verification matrix](implementation-status.md)
for tested environments. The [implementation backlog](implementation-backlog.md)
defines delivery order and acceptance tests. The [benchmark plan](benchmarks.md)
separates exploratory evidence from the tests needed before release.

**Scope.** Classification, regression, dense prediction, sequences, adaptive
computation, multi-view and multi-task learning, alternating optimizers and
teacher–student models all share one ordinary training loop. Leave reinforcement
learning trainers, their hierarchy and their lifecycle unchanged. Run their
existing regression tests when shared code changes. Core stays vendor-neutral.

**Design test.** A researcher can scaffold a project, smoke-test it without
data, implement a dataset wrapper, model and trainer, then select a loss and
metrics through configuration. They can follow the computation by reading the
step methods. They need no tracing calls, preflight graph or checkpoint code.

| Design area | Backlog tasks |
|---|---|
| [Trainer ownership](#1-ownership-and-public-interface) | T06, T11, T19 |
| [Configuration and initialization](#2-configuration-and-initialization) | T07–T08, T11–T13 |
| [Contracts and preflight](#3-contracts-data-and-preflight) | T09–T10, T13–T14 |
| [Execution and diagnostics](#4-execution-state-and-observability) | T01–T05, T30–T31 |
| [Optimization and scheduling](#5-training-lifecycle-and-optimization) | T15–T19 |
| [Metrics and evaluation](#6-metrics-and-evaluation) | T20–T24 |
| [Recovery and artifacts](#7-recovery-and-artifacts) | T25–T29 |
| [Scaffolding and migration](#8-researcher-experience-and-migration) | T32–T37 |
| [Decision register](#9-decision-register) | [Outstanding gates](implementation-backlog.md#decision-gates-and-deferred-optimization) |

## 1. Ownership and public interface

`BaseTrainer` owns the experiment state, named components and default step
implementations. It composes services for configuration, device execution,
scheduling, metrics, diagnostics and recovery. `Trainer(BaseTrainer)` supplies
the single data-driven lifecycle. Training budgets select the stopping condition.
`StandardTrainer` is the registered default. `SequenceTrainer` and
`AdaptiveComputationTrainer` specialize step behavior, retaining sequence and
carry-state semantics. Project trainers normally subclass `Trainer` directly.

```mermaid
flowchart TD
    Config[Configuration and contracts] --> Trainer
    Base[BaseTrainer] --> Trainer[Trainer]
    Trainer --> Project[Project step methods]
    Trainer --> Specialized[Standard, sequence and adaptive trainers]
    State[TrainingState] --> Trainer
    Trainer --> Accelerator[Accelerator]
    Trainer --> Schedule[ScheduleManager]
    Trainer --> Metrics[Metric managers]
    Metrics --> Snapshot[Evaluation snapshot]
    Snapshot --> Monitor[Independent monitors]
    Trainer --> Recovery[RecoveryManager]
    State --> Context[ExecutionContext]
    Trainer --> Context
    Context --> Trace[Diagnostics, graphs, profiling and logs]
```

| Owner | Responsibility |
|---|---|
| Dataset wrapper | Discover and split data, transform individual samples, collate, report logical batch size and recovery capability. |
| Model | Prepare inputs, run layers in order where practical, return named features and predictions. |
| Criterion | Compute one distinct objective. Reuse an existing registered criterion when appropriate. |
| Trainer | Select components, route inputs, compose and weight losses, order forward/backward passes and request updates. |
| Accelerator | Device preparation, distributed sampling, precision, gradient synchronization, clipping and actual parameter updates. |
| Metric state, metric and manager | Accumulate observations, compute outputs and coordinate their lifecycle respectively. |
| Callback | React to lifecycle events or scheduled work within a declared execution scope. |

The YAML instance name is the runtime key in `models`, `criterions`,
`optimizers`, `schedulers`, `metric_managers` and `callbacks`. `type` selects
the registered implementation. Preserve callback ordering and stable instance
IDs across save and restore. Use singular `dataset`, `trainer` and `accelerator`.
Multiple instances of one type must have independent state unless explicitly shared.

### Default computation

The default single-objective path expects a single unambiguous model, criterion
and optimizer and a scalar `loss`. Built-in routing must satisfy their contracts.
A trainer can override `forward_step` or individual steps. When the standard
route is ambiguous, report which step needs explicit routing. Never silently
pick the first entry. The framework owns mode switching, precision, metric
dispatch and accounting. It releases step tensors once consumers have finished.

A generated project shows all four methods even where the defaults suffice.
This example extends it to two separate registered criterions. The auxiliary
criterion consumes the features directly through `TensorInput`.

```python
@register_trainer("classification")
class ClassificationTrainer(Trainer):
    def forward_step(self, batch_data: dict) -> dict:
        model = self.models["classifier"]
        classification = self.criterions["classification"]
        regularizer = self.criterions["regularizer"]

        predictions = model({"image": batch_data["image"]})
        primary = classification({
            "logits": predictions["logits"],
            "label": batch_data["label"],
        })
        auxiliary = regularizer(predictions["features"])
        return {
            **predictions,
            "classification_loss": primary["loss"],
            "regularization_loss": auxiliary["loss"],
            "loss": primary["loss"] + self.trainer_config["weight"] * auxiliary["loss"],
        }

    def train_step(self, batch_data: dict, batch_idx: int) -> dict:
        outputs = self.forward_step(batch_data)
        self.backward(outputs["loss"])
        self.optimizer_step("classifier")
        return outputs

    def validation_step(self, batch_data: dict) -> dict:
        return self.forward_step(batch_data)

    def test_step(self, batch_data: dict) -> dict:
        return self.forward_step(batch_data)
```

**Alternating optimization.** A GAN may implement `train_step` directly.
For the discriminator, detach generated images, run real and fake inputs through
the discriminator and invoke its own criterion. Use its successful update count
to decide when the generator runs. For the generator, temporarily freeze the
discriminator parameters, preserve differentiation through its computation to
the generator and restore the flags even on failure. Use a separate generator
criterion. Keep each gradient contribution associated with its optimizer.
Validation and testing may use different paths. Smoke checks invoke these same
methods. Component dictionaries provide access, never an implied execution order.

## 2. Configuration and initialization

One resolver serves single runs, inspection, validation, smoke tests, sweeps
and remote dispatch. Record each effective value's source and dependency chain.
Normalize YAML scalars consistently across commands. Keep secret values out of
reports and published snapshots.

```yaml
# Illustrative experiment overrides
extends: ../configs/base.yaml
presets: [accelerators.ddp_4]

variables:
  embedding_dim: 512
  epochs: 100

dataset:
  name: classification
  classes: [cat, dog, horse]
  height: 224
  width: ${dataset.height}
  batch_size: 32

models:
  classifier:
    type: resnet_example
    embedding_dim: ${variables.embedding_dim}

criterions:
  classification:
    type: crossentropy
  regularizer:
    type: feature_regularizer

optimizers:
  classifier:
    type: adamw
    models: [classifier]
    lr: 0.001

trainer:
  classification:
    iterations: ${variables.epochs * runtime.steps_per_epoch}
    weight: 0.1
    validation_frequency: ${max(1, runtime.steps_per_epoch // 2)}
    checkpoint_frequency: 5000
    test_frequency: 0

metric_managers:
  classification:
    type: generic
    metrics: [accuracy, f1]
```

### Composition and references

1. Resolve relative `extends` from the declaring file. Merge base, selected
   presets in order and explicit experiment overrides. Merge maps recursively,
   replace lists and scalars. Explicit null retains its field-specific semantics.
2. Retain sweep templates and `preset:` selections. Preset definitions follow
   bundled, repository, experiment and template precedence. Apply template then
   user fixed values, explicit accelerator/executor choices, selected grid
   combination and constraint assignments, then seed. A grid override replaces
   any inherited expression at that path. Each run owns an independent copy.
3. Resolve references against the resulting run. Preserve types for whole
   references, copy collections and stringify scalar substitutions in text.
   `variables` is optional. Support dotted keys, numeric list indices, chained
   references, parentheses, unary signs, `+ - * / // %` and the allowlist
   `min, max, ceil, floor, round, ceil_div, exact_div, len`. Prefer an exact
   dotted path where a hyphenated key would be ambiguous. Use spaced operators
   in examples. Reject executable code, arbitrary calls, cycles, invalid
   operands, non-finite results and silent fractional truncation.
4. Resolve semantic defaults and validate constraints as their dependencies
   become available. A reference may depend on derived values. Build one
   dependency graph including the sources of these values. Reject dependencies
   that cannot be available before consumption. Distinguish an unknown path
   from a known value awaiting its producer.
5. Sweep selection, resource requests and unique run names must be decidable
   before dispatch. Apply run-name interpolation to resolved static values.
   Validate all combinations and group equivalent errors before launching any.
   Preserve write-free preview, concrete launch snapshots for dry runs and the
   original selected runs on resume.

### Availability and precedence

| Stage | Newly available information | Required before proceeding |
|---|---|---|
| Static | Explicit config, presets, registry metadata, resolvable contracts and semantic defaults | Resource selection, component identities and launch fields |
| Accelerator | Actual world size, device type, distributed mode | Data partitioning and device-dependent settings |
| Prepared data | Split sizes when reliable, per-device batch size, synchronized training cycle length and local evaluation lengths | Data-dependent budgets |
| Training plan | Budget, nominal global and effective batch sizes and predictable optimizer counts | Dependent optimizers, schedulers and callbacks |

Resolve each dependency once when ready. Mark it `RESOLVED`, `DEFERRED` or
`INVALID`. Delay consuming a field until its owner needs it. The trainer can
exist before the training budget is bound. Prepare distributed loaders separately
from computational components. Freeze resolved values before execution.

Examples include `runtime.world_size`, `runtime.steps_per_epoch`,
`runtime.train_dataset_size`, `runtime.batch_size_per_device`,
`runtime.global_batch_size`, `runtime.effective_batch_size`,
`runtime.total_iterations` and `runtime.optimizer_steps.generator`. Expose
`runtime.total_optimizer_steps` only when unambiguous. Distinguish planned
counts from live counters. An arbitrary Python schedule may have no predictable
total. Require a supplied schedule horizon when needed. A streaming source with
unknown length can still use an iteration budget.

A value cannot determine its own producer. Reject a batch size depending on
`runtime.steps_per_epoch` before building that loader. Keep rank-local values in
the execution context. Check agreement on shared execution decisions once
during distributed setup, allowing different local validation lengths.

Use explicit component configuration, declared defaults, known connected
semantic information, then standard defaults. A hard constraint remains binding.
Report both sources and the affected route when values disagree. Derive the
semantic class count from ordered `dataset.classes` when present. Require a
mapping only where applicable. Distinguish `num_classes` from `output_dim`.
Two labels with one binary logit can be valid. Three directly routed class
indices into a two-logit cross-entropy head are incompatible.

## 3. Contracts, data and preflight

Declare required keys at computational boundaries. Dictionary inputs are
preferred. `TensorInput` explicitly accepts a tensor. Every prediction, loss,
metric result and step output is a dictionary, including singleton outputs.
Control APIs such as `optimizer_step` can return a boolean. Dataset contracts
describe transformed sample outputs. Standard collation derives batch structure.

```python
class ClassificationDataset(BaseWrapper):
    outputs = {"image": ImageSpec(), "label": ClassLabelSpec(), "path": StringSpec()}
    batch_size_key = "image"

class FeatureRegularizer(BaseCriterion):
    inputs = TensorInput()
    outputs = {"loss": TensorSpec(shape=())}
```

- Keys are required. Dtype, rank, shape, device and bounds are optional.
  `TensorSpec` and `ValueSpec` support semantic helpers for images, class
  labels, masks, tokens, strings and lists. Resolve configured dimensions
  automatically with explicit overrides. Avoid inferring semantics from spelling.
- Bind `Dim("B")` or `"B"` within an invocation. `BatchDim()` represents the
  logical sample count. `ConfigDim("embedding_dim")` reads resolved component
  configuration. Support `2 * B`, `H // 2`, ceiling and exact division, bounds
  and multiples. Require a binding source before evaluating derived dimensions.
  Report unresolved symbols at the consuming boundary. Avoid equation solving.
- `Trainer.get_batch_size` delegates to the wrapper's overridable method with
  `batch_size_key` and `batch_dim`. Compute once after preprocessing. Two
  views of 32 samples count as 32. Separate logical samples, computation
  rows, loss normalization weights and metric observations.
- Check required structure and declared metadata on each call. Compile checks
  once. Sample expensive value scans unless explicitly required. Raise a
  contract error with path, phase, rank, observed and expected values. A missing
  standard image key must never disable output validation.

| Check | Data source | Guarantee |
|---|---|---|
| `dl-run --validate-only` | Registry metadata and config | Reject proven incompatibility, unresolved required static inputs and cycles. Report deferred routes. |
| `dl-smoke --synthetic` | Contract-generated samples | Exercise disposable real trainer steps, criterions, metrics and contract checks on observed paths. |
| `dl-smoke` | Requested actual split | Exercise the same computation with real preprocessing and collation. |
| Normal execution | Live calls | Validate observed routes, including branches missed in smoke tests. |

Read synthetic contracts from registered classes without constructing a wrapper
that scans files or connects to storage. Prefer an optional class-level
`generate_synthetic_sample` override for coupled fields. Otherwise generate
seeded, valid samples using the resolved constraints and a small batch
(proposed default four). Reuse standard collation. Report unavailable custom
collation and missing metadata. Never silently substitute real and synthetic data
for one another. Synthetic lengths cannot define the real training budget.

Smoke tests use disposable components, isolated temporary outputs and no
external tracking or persistent weight changes. Execute real optimization
where training steps require it. Distinguish declared, observed and unobserved
paths. Avoid duplicate preflight methods or mandatory scenario definitions.

## 4. Execution state and observability

**TrainingState** persists completed iterations, completed data cycles, cycle
cursor, samples seen, successful and skipped updates per optimizer, pending
contributions, scheduler steps, evaluation IDs and counts. State transitions
occur once at the relevant boundary. The trainer owns mutable state.

**ExecutionContext** provides transient run/attempt IDs, global/local rank,
world size, phase, optional stage, component type and instance, invocation,
logical batch size and a view of current counters. Use context-local nested
scopes, cached identifiers and cheap feature flags. Restore scope on exceptions.
Propagate explicit immutable IDs to asynchronous work. Component boundaries are
automatic. `with self.execution.stage("generator_update")` is optional.

### Distributed diagnostics first

Every rank records its own timeline without a diagnostic collective. Write a
critical entry **before** entering a potentially blocking operation. Distinguish
entry, host return, asynchronous completion when observable and exception.
Record the first failure before attempting coordinated error propagation.
A process can disappear without executing cleanup.

- Maintain full routine history in compressed, independently recoverable blocks
  per run, attempt and global rank. Default to adaptive pressure handling with
  explicit loss ranges. Offer a blocking mode. Persist event definitions with
  stable IDs. Provide report, compact and delete operations scoped to an attempt.
- Pair the writer with a preallocated, pre-touched shared memory-mapped ring
  for critical events. Prototype sizing is 16,384 retained entries of 64 bytes,
  a spare slot, sequence numbers, integrity checks and publication markers.
  Preserve the first failure separately. Detect wrap, gaps and incomplete
  records. Process-level recovery cannot guarantee node or storage durability.
- Instrument framework-owned communication and supported distributed API
  boundaries. Include process group, group-local sequence, operation, semantic
  site (including manager and output), rank and tensor metadata. Compare
  participating ranks at compatible collective boundaries. Unequal local batch
  counts alone are normal. Distinguish an incompatible call, a missing peer
  and a slow rank with insufficient evidence to assign blame.
- Document coverage gaps for cached aliases, compiled calls and native DDP
  collectives. Correlate native NCCL traces when available. Avoid changing
  reduction behavior to obtain traces. An independent node watchdog is
  optional. Remote collection belongs in `dl-azure`.

### Profiling and actual tensor flow

Report per-component counts, inclusive and exclusive host time, medians, tails,
slowest rank, data waits, communication, metric and checkpoint costs. Separate
host submission from device completion. Sample CUDA events and provide
opt-in detailed profiling without synchronizing every component.

Record producer invocation and output key against consumer invocation and
input key. Use step-scoped weak references verified against object identity.
Record metadata only. Track aliases and mutations conservatively. Mark
ambiguous edges, scalar conversions and missing coverage. Do not retain graphs.

Use lightweight routing continuously and sampled producer fingerprints to
notice changes in data flow with identical call order. Capture extended
trainer-side tensor operations outside registered components for the first
few steps of each phase, new routes and periodic samples. A proposed starting
point is three steps and a jittered interval of 100. Allow continuous detail
for debugging. If discovery happens after a step, mark partial coverage and
capture the next occurrence. Emit a machine-readable graph and an interactive
report with observed coverage. Sampling cannot guarantee every transient path.

Adaptive tracing walks observed input edges upstream from criterion calls,
backward, metric state updates and supported collective operands. Cache the
decision by phase and normalized route. Pin only regions requiring operation
tracking, even when a critical producer has appeared stable. Keep direct
handoffs inexpensive. A region used for both critical and auxiliary work
inherits the higher tracing cost. Track accumulated state contributions
across steps using manager, split, evaluation, state and field metadata.
Persist repeated routes as interned recorder definitions, independent of
the bounded display graph. Compare those histories offline without adding
communication, and surface partial and inferred evidence.

## 5. Training lifecycle and optimization

One loop obtains the next coordinated batch, preprocesses and transfers it,
runs the requested step, updates accounting and services due operations.
Track the actual training cycle separately from iterations and reporting
windows. Preserve coordinated error propagation, sampler epoch changes,
data refresh and the existing shorter-rank training replay policy. Never
replay evaluation samples merely to equalize ranks.

| Exclusive budget | Completion |
|---|---|
| `iterations` (default unit) | Count completed training batches per rank. |
| `epochs` | Count completed shared training cycles. Require a reliable end or explicit cycle definition. |
| `optimizer_steps` | Count successful updates. Infer a sole optimizer or require `reference_optimizer`. Guard repeated skipped updates. |

Show the selected budget, nominal batch sizes, accumulation, planned updates
and known or estimated cycle counts before training. For a uniform batch,
global size is per-device size times world size. Multiply by the corresponding
accumulation target for nominal effective size. Use actual observations for
partial batches and weighted losses.

### Optimizer boundaries

1. Associate each gradient contribution with an optimizer. Inherit accelerator
   accumulation defaults and allow per-optimizer overrides. Count a logical
   contribution once even if its loss contains multiple terms. Preserve the
   correct normalization weight for uneven contributions.
2. In a predictable single-optimizer path, establish synchronization and
   autocast before forward. For custom paths, support an optional
   `optimization_context("generator")` around the relevant forward and
   backward. If intent is unknown, synchronize normally. PyTorch's
   [DDP no_sync guidance](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)
   requires the forward inside the scope.
3. Keep scaling stable throughout a pending window. Unscale once, normalize,
   clip relevant parameters, attempt the update and clear only owned gradients.
   Use independent scalers for disjoint paths where appropriate. Shared
   backward passes require coordinated scaling. Reject unsupported overlapping
   parameter ownership explicitly. See [PyTorch AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html).
4. Return true from `optimizer_step(name)` only for a successful update.
   Advance the corresponding counter, EMA, update-driven schedulers and handlers
   exactly once. Distinguish accumulation and overflow events. Coordinate
   decisions that could diverge across ranks.
5. Carry accumulation across data cycles by default. At an iteration or epoch
   limit, flush a partial window with correct normalization and synchronization,
   including an optimizer absent on the last batch. Allow explicit `drop`.
   Never extend a budget silently. An optimizer budget must not create an
   extra reference update. Report the terminal policy for other optimizers.

Each LR scheduler binds to a named optimizer, inferred by matching instance
name when possible. Support `optimizer_step` (default), `iteration`, `epoch`,
`validation` with a monitor, and `manual`. Never advance a scheduler twice.

### Scheduling and callbacks

Use one `ScheduleManager` with counters grouped by triggering event.
Integer frequencies always mean iterations. A mapping specifies `every`,
`unit`, optional `optimizer`, `start`, `end` and `at_end`. Lists combine
schedules for one operation.

```yaml
trainer:
  gan:
    optimizer_steps: 100000
    reference_optimizer: discriminator
    log_frequency: 100
    validation_frequency:
      - {every: 100, end: 1000}
      - {every: 2000, start: 2000, end: 80000}
      - {every: 500, start: 80500}
    checkpoint_frequency: {every: 2, unit: epochs}
    test_frequency: 0
callbacks:
  generate_samples:
    frequency: {every: 500, unit: optimizer_steps, optimizer: generator}
```

- Units are iterations, completed epochs, successful named optimizer steps,
  validations, tests and globally processed samples. Require a safe common
  counter for distributed actions. Reject recursive triggers. Handle uneven
  sample counts through coordinated accounting rather than local extrapolation.
- First trigger is explicit `start` or `every`. End is inclusive. Advance the
  next threshold past the observed counter even across jumps. Coalesce overlap
  and delays without shifting the original cadence. Preserve pending requests,
  next thresholds and completed event identities on resume.
- For validation, testing and recovery, zero means final only, null disables
  and a positive interval includes final execution by default. Honor `at_end`
  and deduplicate coincident final triggers. Periodic callbacks default to no
  extra final call. Retain lifecycle hooks alongside optional `on_scheduled`.
- Collect due work at a completed step. Close only due training metric windows,
  run due evaluation, finalize each snapshot once, update monitors and callbacks,
  coordinate stop decisions and capture requested checkpoints with updated
  state. Preserve exact evaluated weights before further updates. Log each
  snapshot once. Do not require every optimizer to have empty gradients for
  validation. Preserve pending gradients, model modes and relevant RNG state.
- Declare callback scope as `all_ranks`, `main_rank` or `per_rank`.
  Main-only work cannot invoke a collective-dependent model path by itself.
  Use deterministic order and record scheduled, deferred and actual execution.

## 6. Metrics and evaluation

```mermaid
flowchart LR
    Inputs[Trainer outputs and batch] --> Prep[Shared preparation]
    Prep --> States[Named split-local states]
    States --> Sync[MetricSyncCoordinator]
    Sync --> Final[Finalized states]
    Final --> Metrics[Independent metrics]
    Metrics --> Result[Evaluation snapshot]
    Result --> Monitors[Monitors and callbacks]
    Result --> Logs[Logs, diagnostics and plots]
```

- Register `MetricState` independently. Provide sum, count, weighted mean,
  minimum, maximum, moments, histogram, concatenation and collection.
  `accumulate` produces named contributions. Default `finalize` can be identity.
  Optional grouped `@state_outputs` computations run once when needed and
  read synchronized state. Allow custom lifecycle implementations.
- A metric declares bindings such as `{"tp": "classification.tp"}` and
  named outputs. `compute(inputs)` consumes finalized state. Avoid metric
  chains and state-to-state dependencies. Share batch intermediates in the
  manager's preparation step. Keep tensors on device while practical.
- The generic manager resolves `metrics`, `states` and `shared` from config.
  Share only compatible type, configuration, split and input bindings.
  Explicitly named independent states stay independent. Custom managers can
  override setup, preparation, computation, postprocessing and plotting.
- Cache one immutable snapshot per evaluation ID. Independent training,
  validation and test windows reset only at their own boundaries. Detach data
  retained beyond the current step. Never average per-rank percentages.
- Synchronize after local evaluation. Build the same ordered plan on every
  rank, including empty ranks with neutral contributions. Reject globally
  empty evaluation. Pack compatible reductions by group, device, dtype and
  operation. Exchange aligned lengths, gather variable-length inputs in bounded
  chunks for exact AUROC, compute large artifacts on the main rank and share
  small values and statuses. Histogram approximation requires opt-in.
  Start with one coordinator per manager. Keep cross-manager packing possible.
  Prevent duplicate sampler padding from biasing observations.
- Uneven evaluation requires a forward path safe for unequal call counts.
  Resolve DDP buffer consistency before the loop and avoid per-batch
  collective dependencies there. Report unsupported collective-dependent
  evaluation paths. All ranks agree on plan and failures before publishing.
  Include main-rank computation errors. A dead peer needs timeout and recorder
  diagnostics, since a normal error broadcast may no longer be possible.

### Results and monitoring

Wrap ordinary output dictionaries into per-key `MetricResult` values with
status, count, reason and evaluation identity. Distinguish `VALID`,
`UNDEFINED`, `SKIPPED`, `NON_FINITE` and `ERROR`. Preserve valid sibling
outputs. Mathematical undefinedness is reportable. Unexpected exceptions,
contract violations and globally empty evaluation fail coherently.

`MetricMonitor` is shared code. Best weights, early stopping and metric-driven
schedulers retain independent state by stable callback or scheduler ID and
metric key. Specify min/max, absolute delta and multi-target any/all policies.
Distinguish best observed value from the threshold improvement reference.
Relative deltas, smoothing and minimum observations are optional and disabled
by default. Count each evaluation once. Invalid results cannot become best.
Only valid non-improvements consume convergence patience. Track persistent
invalid observations separately and distinguish monitoring failure from
convergence. Emit a null best value when none was valid. Define and migrate
metric units explicitly before interpreting historical thresholds.

## 7. Recovery and artifacts

Keep recovery separate from metric-selected weights and explicit manual saves.
Record the request time, captured iteration, publication time and any delay.

### Capture policy

At a completed, coordinated iteration, capture immediately if no optimizer
has pending contributions. For routine recovery, defer briefly when a clean
boundary is predictably near. Bound deferral by both iterations and elapsed time,
using a coordinated decision. If the bound is reached, the next clean boundary
is unknown or a healthy job receives an urgent request, include pending state.
A checkpoint request never flushes or drops gradients to simplify serialization.

Capture replicated weights, trainable criterions, optimizer moments, scheduler
and EMA state, scaler state, budgets, counters, pending schedules, callbacks,
monitors, metric windows and configuration identity. Store state once only
when replication is known. Store each rank's distinct gradients by stable
parameter identity, dtype, scaling, normalization and synchronization status.
Preserve absent versus zero gradients and aliases. Capture local buffers,
RNG streams, sampler, consumed cursor, split selection, dataset and worker
state as required. Account for prefetch. Include sequence and adaptive carry
state when needed by the next step.

For ordered, nonpersistent map-style workers, save the cycle-start generator
states and sampler epochs alongside the checkpoint RNG. Recreate workers
with the same initialization and replay valid training batches on each rank.
The original queue can be discarded because prefetch follows the same task
order. Check raw batch counts and training generator positions before restoring
checkpoint RNG. Keep worker eligibility and topology in each rank's payload.
Publish the aggregate result with the existing writer receipts.

### Publication protocol

1. Agree on checkpoint identity and required participants on the training
   path. Stage an immutable snapshot. Writers cannot retain mutable live tensors.
2. Write shared and rank-specific files under a new recovery ID. Background
   writers perform local persistence only. Rejoin the protocol at a common
   control point. Avoid collectives from writer threads on the training group.
3. Verify expected files, sizes, checksums, format version, run and attempt IDs,
   world size, counters and configuration fingerprint. Publish a complete
   manifest, then update `latest.json` atomically where supported. Use storage
   backend commit semantics remotely. Retain the previous valid checkpoint until
   the new commit succeeds. Ignore incomplete generations on restart.
4. Coordinate failure reporting. Permit one in-flight recovery per rank.
   Coalesce routine requests while retaining the newest pending request.
   Preserve evaluated best weights separately. Drain required writes on exit
   or surface a failure. An abrupt kill can lose all work since the last commit.

### Staging and restore

Prefer a reusable pinned host pool on CUDA. Order transfers after all source
producers. Gate subsequent mutations on copy-completion events and reserve
host buffers until the writer releases them. Include CPU objects in snapshot
ownership. If the source cannot be protected, clone independently or save
synchronously. CPU execution can stage an independent host copy. Consider
independent GPU clones for additional throughput and double-buffered chunking
for limited host staging when VRAM permits. Both measured variants still
needed a full GPU snapshot. Record actual fallback reasons.

Default to strict same-topology recovery. Check the capabilities of every
participant, including dataset rewind and worker randomness. Reject a claimed
strict continuation if any required state is unavailable. Restore before the
next consumption or update, with RNG restored after setup that consumes it.
Report separately whether saved state matches exactly, continued computation
is numerically equivalent and continued computation is bitwise identical.
Weights-only loading begins a new training history. Topology-changing recovery,
averaged pending gradients and replay of optimizer updates from an earlier
clean checkpoint remain future work.

### Logical run layout

Keep existing run and sweep roots and the paths consumed by analysis tools.
The following paths are relative to one run's artifact root.

```text
config.yaml                 original experiment definition
launch_config.yaml          reproducible launch inputs
resolved_config.yaml        actual effective settings
config_sources.json         provenance
run_info.json
metrics/{history,summary}.json
logs/
checkpoints/
  best.pth
  latest.json
  recovery_<id>/
    manifest.json
    shared.pth
    ranks/rank_<global-rank>.pth
diagnostics/attempt_<id>/
  contracts.json
  execution_graph.json
  execution_graph.html
  performance.json
  report.html
  ranks/rank_<global-rank>/
    events.zst
    flight_recorder.bin
```

## 8. Researcher experience and migration

`dl-init` generates `configs/{base,base_sweep,presets}.yaml`,
`experiments/{debug,lr_sweep}.yaml`, an experiment log, bootstrap, project
dataset wrapper, example model with a readable forward pass, a separate working criterion under
`src/criterions/` and explicit trainer steps. Use an inheriting debug config.
Keep project-specific components local. Add optional components through
`dl-core add`. Avoid maintaining a second hand-written dummy model batch.
The generated tutorial shows the actual data flow, synthetic smoke check,
real-data checks, named experiments, sweeps and artifacts.

The generated `AGENTS.md` must teach these responsibilities with one ordinary
step, a two-criterion example, alternating updates and a preflight checklist.
Include this instruction for coding agents.

> Explain any interaction the normal patterns cannot express. Identify the
> limiting pattern, proposed approach, implications and guarantees affected.
> Ask the user before implementing an architectural departure. Multiple models,
> separate losses, alternating optimization, optional `forward_step` and custom
> metric managers are supported patterns.

Keep `CLAUDE.md` pointing to `AGENTS.md`. Refresh previews must preserve
the user's opportunity to review project-specific and extension instructions.
Guidance refresh does not migrate code. Provide a migration guide covering
old trainer bases, implicit `main` keys, direct loss calls, scalar returns,
callback identities, metric units, run-name interpolation and checkpoint
formats. Prefer explicit migrations to long-lived duplicate engines.

Core owns structured scaffold and artifact interfaces. `dl-azure` owns remote
dispatch, storage, preemption and optional remote diagnostic collection.
`dl-mlflow` and `dl-wandb` consume finalized snapshots and published artifacts.
Test local and combined consumers. Never require a vendor package for the
ordinary local workflow.

## 9. Decision register

These resolutions constrain implementation. Numerical defaults below are
proposals to validate against the [benchmark plan](benchmarks.md).

| Tension | Resolution |
|---|---|
| Simple projects and detailed validation | Only keys are mandatory. Semantic declarations make the shipped example synthesizable. |
| Static proof and arbitrary Python | Prove known connections, observe the rest and label gaps. Avoid implicit key matching. |
| Explicit steps and automatic DDP | Select the accumulation scope before forward where possible. Otherwise use the safe synchronized path. |
| Three budgets and one engine | One loop, separate counters, explicit stopping predicate and independent schedule units. |
| Uneven input and equal collectives | Coordinate training cycles. Allow uneven evaluation with a shared finalization plan. |
| Requested time and safe execution | Save pending work without shifting schedule cadence or substituting later weights for best. |
| Full history and bounded overhead | Compress history, expose gaps, keep a critical ring and label sampled graph coverage. |
| Exact snapshot and numerical continuation | Test each guarantee separately with an uninterrupted reference. |
| Portable launch and runtime values | Freeze dispatch inputs first and retain the fully resolved runtime snapshot separately. |

**Provisional parameters.** Test synthetic batch size 4, three initial graph
steps per phase, 100-step sampling with 20% jitter, 16,384-record history
blocks, three consecutive invalid observations for the optional failure policy,
recovery delay up to four iterations or ten seconds, one active recovery and
two committed generations retained. Choose final limits from representative
workloads. Expose overrides outside the beginner template.

**Decisions still requiring evidence.** Bound mixed-precision support for
optimizers sharing parameters or gradients. Decide whether cross-manager
packing warrants additional complexity. Establish performance limits, remote
storage guarantees and data recovery capabilities by backend. Test native
multi-GPU execution before claiming distributed performance or strict
continuation guarantees. Track these in the [backlog](implementation-backlog.md).
