# Ordinary training implementation backlog

[Target architecture](training-architecture.md) · [Benchmark protocols and evidence](benchmarks.md)

**Status.** Planned. The task IDs below are repository planning references.
The exploratory measurements are evidence for design choices. They do not
complete implementation tasks. No RL trainer changes are in scope.

## How to deliver this work

Each milestone is a parent work package. Each row is independently reviewable.
`Needs` lists hard prerequisites. Rows with satisfied dependencies can proceed
together. IDs remain stable if delivery order changes. Paths are relative to
`src/dl_core/` unless qualified. Proposed module names identify ownership and
may change without splitting one-off operations into extra services.

1. Start at T01. After T02, prioritize the recorder and divergence report on
   the **existing** loop. The main operational problem is a rank hanging during
   evaluation. A full trainer rewrite would delay both diagnosis and comparison.
2. In parallel with diagnostics, settle configuration and the shared trainer
   interface. Separate loader preparation before allowing data-dependent
   scheduling. Build preflight on the same component factories as execution.
3. Complete optimizer correctness before deriving update budgets. Build metrics
   and scheduling independently, then connect them through evaluation identity.
4. Prove synchronous recovery before overlapping writes. Move the researcher
   workflow forward as soon as the public interfaces it uses are tested.
   Companion work can begin with structured extension points.
5. Use the repository's Jira hierarchy when starting substantial implementation.
   Map work items to these IDs. Attach test results, benchmark artifacts and
   relevant migration notes to each change. Keep changes scoped to one package.

```mermaid
flowchart TD
    Base[State and context] --> Diag[Distributed diagnostics]
    Base --> Loop[One trainer lifecycle]
    Base --> Config[Configuration and contracts]
    Config --> Setup[Staged setup and preflight]
    Loop --> Setup
    Diag --> Trace[Execution graph and profiling]
    Config --> Trace
    Setup --> Opt[Optimizer correctness]
    Setup --> Metrics[Distributed metrics]
    Opt --> Schedules[Budgets and schedules]
    Schedules --> Eval[Evaluation and monitors]
    Metrics --> Eval
    Eval --> Restore[Synchronous recovery]
    Restore --> Async[Asynchronous recovery]
    Eval --> Project[Scaffold and agents]
    Project --> Packages[Companion integrations]
    Async --> Packages
    Trace --> Verify[Consumer and release verification]
    Packages --> Verify
```

**Definition of done.** Add positive and negative tests, run the listed
protocols at the relevant scale and record skipped environments. Verify
failure behavior and disabled-feature overhead where relevant. Update the
public guides, template generator, bundled templates and migration examples
together when their behavior changes. Keep regression tests for shared users.
A workstation result cannot close a hardware-specific acceptance gate.
Use the protocol IDs in [benchmarks.md](benchmarks.md) as the test plan.

## Baseline and migration map

These are starting points in the 0.1.16 tree. Keep the original behavior
under test until its replacement passes the relevant acceptance criteria.

| Area | Current implementation and test anchors | Transition |
|---|---|---|
| Lifecycle | [Epoch loop](../../src/dl_core/core/base_trainer.py), [iteration loop](../../src/dl_core/core/iteration_trainer.py), [hierarchy tests](../../tests/test_trainer_hierarchy.py) | Replace the generated multiple inheritance with one project subclass of `Trainer`. Move stopping rules into budget state. |
| Configuration | [Run entry point](../../src/dl_core/single_run.py), [sweep builder](../../src/dl_core/sweep/config/config_builder.py), [config tests](../../tests/test_config_validator.py) | Replace early resolution and first-component selection with the shared staged plan. Rewrite legacy run-name placeholders to the new reference syntax. |
| Batch and smoke | [Dataset](../../src/dl_core/core/base_dataset.py), [smoke CLI](../../src/dl_core/smoke.py), [dataset tests](../../tests/test_dataset_bases.py) | Reuse sample contracts and prepared batches across actual steps. Preserve real-data mode as the default. |
| Optimization | [Standard trainer](../../src/dl_core/trainers/standard_trainer.py), [accelerator](../../src/dl_core/core/base_accelerator.py), [DDP](../../src/dl_core/accelerators/multi_gpu.py) | Replace implicit `main`, global accumulation and backward-only scopes. Name the owner of each optimizer, scheduler and criterion. |
| Distributed evaluation | [Metric manager](../../src/dl_core/metric_managers/standard_manager.py), [metric tests](../../tests/test_metric_pipeline.py), [distributed cycles](../../tests/test_distributed_data_cycles.py) | Preserve training-cycle semantics separately from uneven validation. Migrate metrics and monitored thresholds together. |
| Recovery | [Checkpoint I/O](../../src/dl_core/utils/checkpoint_utils.py), [iteration tests](../../tests/test_iteration_trainer.py), [checkpoint tests](../../tests/test_checkpoint_behavior.py) | Version the manifest. Explain when old main-rank-only saves can restore weights but cannot supply strict training continuity. |
| Scaffold | [Generator](../../src/dl_core/init_experiment.py), [extensions](../../src/dl_core/init_extensions.py), [extension tests](../../tests/test_init_extensions.py) | Change all three companion extension paths that currently search for the literal metric logger block before dropping that anchor. |

## M1. Operational visibility on the current training loop

First deliverable is a report showing the first incompatible distributed
operation by rank. Attach diagnostics to the existing trainer before migration.

| ID | Deliverable and affected paths | Needs | Acceptance criteria | Protocols |
|---|---|---|---|---|
| T01 | Capture baseline fixtures and public interfaces. `tests/`, `scripts/`, `core/` | — | Inventory component keys, loop and callback ordering, artifact consumers and existing checkpoint schemas. Record seeded reference outputs, updates and timings for simple and alternating trainers. Save environment metadata and a repeatable harness. | [P01](benchmarks.md#p01-trainer-baseline-and-execution-context), [P07](benchmarks.md#p07-optimizers-budgets-and-precision) |
| T02 | Persistent state and transient context. `core/base_trainer.py`, `execution/` | T01 | Current loop updates each counter once. Context nests and restores after exceptions, rank IDs use global scope, async work carries the correct attempt and step. State round-trips without logger or tensor-graph retention. | [P01](benchmarks.md#p01-trainer-baseline-and-execution-context) |
| T03 | Rank-local recorder and offline reader. `diagnostics/` | T02 | Enter critical operations before blocking. Retain the first failure, decode versioned definitions, recover intact records after wrap or kill and label corrupt/torn entries. Adaptive overflow reports gaps. Blocking mode drains on orderly shutdown. | [P02](benchmarks.md#p02-recorder-pressure-storage-and-kill-recovery) |
| T04 | Collective instrumentation and comparison. `accelerators/multi_gpu.py`, `core/base_accelerator.py`, `diagnostics/` | T03 | Compare group, sequence, semantic site and operation across participating ranks. Detect different metric keys even with identical shapes. Distinguish waiting, failed and missing ranks. No diagnostic collective or per-layer interception. | [P02](benchmarks.md#p02-recorder-pressure-storage-and-kill-recovery), [P03](benchmarks.md#p03-distributed-divergence-and-liveness) |
| T05 | Per-attempt reports and history maintenance. `cli.py`, `diagnostics/` | T04 | Reconstruct a timeline without live workers. Identify first supported divergence, last entered call, slowest component and incomplete coverage. Compact or remove a selected attempt without changing checkpoints or another attempt. | [P02](benchmarks.md#p02-recorder-pressure-storage-and-kill-recovery), [P03](benchmarks.md#p03-distributed-divergence-and-liveness) |

## M2. One trainer, configuration, contracts and preflight

Provide working defaults and an explicit path for complex computation.
Preserve data-cycle coordination throughout the transition.

| ID | Deliverable and affected paths | Needs | Acceptance criteria | Protocols |
|---|---|---|---|---|
| T06 | Extract `BaseTrainer` and ordinary `Trainer`. `core/base_trainer.py`, `core/iteration_trainer.py`, `core/epoch_trainer.py`, exports | T02 | One ordinary loop drives complete data cycles, replay on shorter training ranks, empty-loader errors, refresh hooks and cleanup. Iteration budgets reproduce existing fixtures. No RL inheritance change. | [P01](benchmarks.md#p01-trainer-baseline-and-execution-context), [P03](benchmarks.md#p03-distributed-divergence-and-liveness), [P07](benchmarks.md#p07-optimizers-budgets-and-precision) |
| T07 | Compose configs and presets. `utils/config.py`, `sweep/template/`, `sweep/config/` | T01 | Single runs and sweeps share file-relative inheritance and preset precedence. Test map merging, list replacement, null, seeds and constraints. Explicit overrides replace references. No cross-run mutation. | [P05](benchmarks.md#p05-configuration-preflight-and-sweeps) |
| T08 | Typed references, expression dependencies and provenance. `utils/config.py`, `utils/config_validator.py` | T07 | Resolve chained values, indices, scalar interpolation and allowed functions. Reject cycles with full paths, invalid types, arbitrary code and impossible initialization order. Retain deferred dependencies and declaration sources. | [P05](benchmarks.md#p05-configuration-preflight-and-sweeps) |
| T09 | Contract declarations and runtime checks. `core/base_model.py`, `core/base_criterion.py`, `contracts/` | T02 | Accept keys-only declarations, semantic specs and direct tensor input. Check dictionary outputs even for unfamiliar input keys. Exercise symbolic, batch and config dimensions and invalid derived relationships. Include phase, rank and invocation in failures. | [P04](benchmarks.md#p04-contracts-batch-size-and-synthetic-inputs) |
| T10 | Dataset sample and batch contracts. `core/base_dataset.py`, `core/base_trainer.py` | T06, T09 | Standard collation derives batch keys. Wrapper and trainer overrides work. Two views of 32 count as 32. Ragged, partial and token-weighted fixtures use their declared denominators. | [P04](benchmarks.md#p04-contracts-batch-size-and-synthetic-inputs) |
| T11 | Named factories and shared step defaults. `core/registry.py`, `trainers/standard_trainer.py`, `single_run.py` | T06, T08, T09 | Same keys in config, trainer, preflight and callbacks. Two instances of one type are independent. Bind optimizer parameter groups and scheduler ownership explicitly. Standard defaults and explicit overrides agree. Reject ambiguous implicit routing. | [P05](benchmarks.md#p05-configuration-preflight-and-sweeps), [P07](benchmarks.md#p07-optimizers-budgets-and-precision) |
| T12 | Staged setup and distributed loader preparation. `core/base_trainer.py`, `accelerators/` | T10, T11 | Prepare loaders before consuming training-plan values. Identify unknown stream lengths. Reject wrong-stage dependencies before constructing affected components. Check shared configuration across ranks, exempting legitimate local differences. | [P03](benchmarks.md#p03-distributed-divergence-and-liveness), [P05](benchmarks.md#p05-configuration-preflight-and-sweeps) |
| T13 | Static preflight and launch snapshots. `single_run.py`, `sweep/config/config_builder.py`, `component_describer.py` | T12 | Static checks do not instantiate a data-scanning wrapper or model. Reject proven class-count and monitor conflicts, allow valid one-logit binary heads and defer unknown trainer routes. Validate combinations before launch. Preview writes nothing. Resume uses original launch inputs. | [P05](benchmarks.md#p05-configuration-preflight-and-sweeps), [P13](benchmarks.md#p13-scaffold-migration-and-integrations) |
| T14 | Contract-driven synthetic and real smoke paths. `smoke.py`, `dataset_inspect.py` | T13 | Synthetic mode works with an unimplemented dataset wrapper, uses deterministic constraints or custom sample override and reports missing metadata. Real mode never substitutes synthetic data. Exercise the actual steps without persistent weight, tracker or dataset side effects. Report unobserved branches. | [P04](benchmarks.md#p04-contracts-batch-size-and-synthetic-inputs), [P05](benchmarks.md#p05-configuration-preflight-and-sweeps) |

## M3. Optimizer correctness, budgets and scheduling

| ID | Deliverable and affected paths | Needs | Acceptance criteria | Protocols |
|---|---|---|---|---|
| T15 | Independent accumulation and ownership. `core/base_accelerator.py`, `accelerators/`, `core/base_trainer.py` | T12 | Each optimizer counts only its own contributions. Normalize weighted partial windows, including an optimizer absent on the final batch. Verify flush and drop. Reject ambiguous shared-parameter configurations. | [P07](benchmarks.md#p07-optimizers-budgets-and-precision) |
| T16 | DDP and precision scopes. `accelerators/multi_gpu.py`, `accelerators/single_gpu.py` | T04, T15 | Correctly scope forward and backward under accumulation. Verify a safe synchronized fallback, constant scaling within a window and coordinated overflow handling. A skipped update changes no success counter, scheduler or EMA. | [P03](benchmarks.md#p03-distributed-divergence-and-liveness), [P07](benchmarks.md#p07-optimizers-budgets-and-precision) |
| T17 | Budgets, LR policies and actual update events. `core/`, `schedulers/` | T16 | Default to iterations. Enforce one budget. Count completed cycles and successful named updates. Test overflow, no-progress guard and exact stop at target. Unpredictable totals remain unavailable. Advance each scheduler and matching EMA once per configured event. | [P05](benchmarks.md#p05-configuration-preflight-and-sweeps), [P07](benchmarks.md#p07-optimizers-budgets-and-precision) |
| T18 | Common schedules and callback dispatch. `core/base_callback.py`, `callbacks/`, `execution/` | T17 | Normalize integer, mapping and list forms. Test start/end, null, zero, final calls, global sample jumps and named optimizer triggers. Deduplicate overlaps and preserve cadence on delay and resume. Distinguish lifecycle hooks from `on_scheduled`. Honor all three rank scopes. | [P03](benchmarks.md#p03-distributed-divergence-and-liveness), [P08](benchmarks.md#p08-scheduling-and-callback-semantics) |
| T19 | Migrate ordinary specializations. `core/sequence_trainer.py`, `core/adaptive_computation_trainer.py`, `trainers/standard_trainer.py` | T14, T17 | Sequence masks, carry state, teacher forcing and class-stream refresh retain intended behavior. Expose required recovery state. Use the shared loop for a two-criterion example and an alternating GAN. No duplicate computation for smoke. | [P04](benchmarks.md#p04-contracts-batch-size-and-synthetic-inputs), [P07](benchmarks.md#p07-optimizers-budgets-and-precision), [P13](benchmarks.md#p13-scaffold-migration-and-integrations) |

## M4. Evaluation, metrics and monitoring

| ID | Deliverable and affected paths | Needs | Acceptance criteria | Protocols |
|---|---|---|---|---|
| T20 | Metric state registration and primitive accumulators. `core/registry.py`, `core/base_metric.py`, `metric_states/` | T09 | All primitive states match independent references on partial batches and merge correctly. Custom states round-trip. Metric output keys and grouped computation are validated. No retained autograd history. | [P09](benchmarks.md#p09-shared-metrics-and-uneven-evaluation) |
| T21 | Generic manager and input bindings. `core/base_metric_manager.py`, `metric_managers/` | T11, T20 | Resolve metrics and required states from config. Deduplicate only compatible bindings. Keep splits separate. Shared preparation and requested grouped outputs each run once. Custom managers can override coordination without hidden dependencies. | [P09](benchmarks.md#p09-shared-metrics-and-uneven-evaluation) |
| T22 | Distributed coordinator. `metric_managers/`, `accelerators/` | T04, T12, T21 | Pack compatible reductions per manager. Support empty rank zero, uneven samples, bounded variable gathers and exact AUROC. Avoid padding bias. Report no global samples and conflicting plans coherently. Verify uneven forwards do not require unmatched collectives. | [P03](benchmarks.md#p03-distributed-divergence-and-liveness), [P09](benchmarks.md#p09-shared-metrics-and-uneven-evaluation) |
| T23 | Result status, snapshots and metric units. `metrics/`, `metric_managers/` | T22 | Preserve valid siblings when another output is undefined. Propagate rank-local and main-only exceptions coherently. Share one evaluation snapshot across logging, plots and callbacks. Document units and migration for percent versus fraction. | [P09](benchmarks.md#p09-shared-metrics-and-uneven-evaluation), [P10](benchmarks.md#p10-monitoring-and-tracking) |
| T24 | Independent monitors and lifecycle order. `callbacks/checkpoint.py`, `callbacks/early_stopping.py`, `schedulers/`, `core/` | T18, T23 | Separate monitor IDs and state. Test min/max, any/all, optional smoothing, minimum counts, deltas and invalid limits. Never consume patience on duplicate logs. Evaluation preserves pending gradients. Best weights match the evaluated state. Logging windows survive extra validation calls. | [P08](benchmarks.md#p08-scheduling-and-callback-semantics), [P10](benchmarks.md#p10-monitoring-and-tracking) |

## M5. Recovery, profiling and execution graphs

Graph tasks can start when the recorder and contract interfaces are available.
Recovery depends on all stateful participants.

| ID | Deliverable and affected paths | Needs | Acceptance criteria | Protocols |
|---|---|---|---|---|
| T25 | Versioned state registry and restore capabilities. `core/`, `recovery/` | T19, T24 | Stable component IDs map shared and local state. Preserve RNG, sampler, cursor, prefetch constraints, adaptive carry, pending gradients and normalization, metric windows, callbacks and schedule state. Strict resume rejects unsupported sources and incompatible topology before mutation. | [P11](benchmarks.md#p11-recovery-equivalence-and-failure-injection) |
| T26 | Synchronous recovery and publication. `utils/checkpoint_utils.py`, `recovery/` | T25 | Agree on ID, verify all files and publish the manifest before advancing latest. Corrupt, partial, stale and interrupted writes leave the previous valid checkpoint available. Reconstruct rank-local pending state and handle absent gradients. | [P03](benchmarks.md#p03-distributed-divergence-and-liveness), [P11](benchmarks.md#p11-recovery-equivalence-and-failure-injection) |
| T27 | Adaptive capture and preemption. `recovery/`, `core/` | T26 | Bound delay by both clocks with rank agreement. Capture pending state on unknown boundaries or urgent requests. No optimizer step is caused by saving. Record request, capture and committed iterations. Keep selection and recovery independent. | [P08](benchmarks.md#p08-scheduling-and-callback-semantics), [P11](benchmarks.md#p11-recovery-equivalence-and-failure-injection) |
| T28 | Protected asynchronous staging. `recovery/`, `accelerators/` | T27 | Gate mutations on source transfers, reserve host buffers until release and freeze CPU metadata. Demonstrate correct stream ordering and safe CPU and synchronous fallbacks. Prove correctness before enabling asynchronous defaults on a backend. | [P12](benchmarks.md#p12-asynchronous-writer-safety-and-performance) |
| T29 | Writer lifecycle, pressure and retention. `recovery/`, `diagnostics/` | T28 | Bound in-flight snapshots and pending requests. Coalesce routine saves and preserve best/manual requests. No writer-thread training collectives. Surface failures on all live ranks. Drain on normal exit. Retain the previous generation until publication. Report stalls, slowest writer and fallback reasons. | [P03](benchmarks.md#p03-distributed-divergence-and-liveness), [P11](benchmarks.md#p11-recovery-equivalence-and-failure-injection), [P12](benchmarks.md#p12-asynchronous-writer-safety-and-performance) |
| T30 | Component and rank profiling. `execution/`, `profiling/` | T05, T09 | Report exclusive and inclusive durations, data waits, communication and slowest rank. Distinguish host return from sampled GPU completion. No global synchronization per boundary. | [P01](benchmarks.md#p01-trainer-baseline-and-execution-context), [P03](benchmarks.md#p03-distributed-divergence-and-liveness), [P06](benchmarks.md#p06-profiling-and-tensor-lineage) |
| T31 | Tensor flow and interactive reports. `execution/`, `diagnostics/`, `profiling/` | T30 | Record invocation and key lineage, scope, aliases, mutations and unknowns. Capture phase starts and resample new paths. Detect same-order changes when observed. No retained computation graphs. Link timeline to graph and coverage limits. | [P06](benchmarks.md#p06-profiling-and-tensor-lineage) |

## M6. Researcher workflow, companions and release verification

| ID | Deliverable and affected paths | Needs | Acceptance criteria | Protocols |
|---|---|---|---|---|
| T32 | Structured scaffold extension API. `init_extensions.py`, `init_experiment.py`, `templates/` | T07 | Merge config mappings and named callback instances without matching YAML text. Protect project-owned files. Repeated composition is idempotent. Test changed formatting and absent optional callbacks. | [P13](benchmarks.md#p13-scaffold-migration-and-integrations) |
| T33 | Project templates, component generation and agent guidance. `init_experiment.py`, `component_scaffold.py`, `templates/` | T14, T19, T24, T32 | Preserve the old extension anchor until T34 and T35 have migrated. Fresh project includes real wrapper skeleton, contract-driven synthetic route, separate working criterion, explicit steps, generic metrics, inheriting debug config and aligned sweep paths. Generated AGENTS includes two-loss and GAN guidance and departure approval rule. CLAUDE points to it. Refresh previews changes. | [P05](benchmarks.md#p05-configuration-preflight-and-sweeps), [P13](benchmarks.md#p13-scaffold-migration-and-integrations) |
| T34 | Tracking extensions. `dl-mlflow` and `dl-wandb` repositories, `init_extension.py` and callbacks | T24, T29, T32 | Both consume one finalized snapshot per evaluation and upload committed artifacts only. Exercise main-rank behavior, stable callback IDs and offline doubles. No hardcoded text anchors or mandatory tracking dependencies. | [P10](benchmarks.md#p10-monitoring-and-tracking), [P13](benchmarks.md#p13-scaffold-migration-and-integrations) |
| T35 | Azure integration. `dl-azure` repository, scaffold, executor and storage adapters | T05, T13, T29, T32 | Resource selection is static. Test launch and resolved snapshots, attempt-specific telemetry, preemption deadline and remote manifest visibility using a storage double. Verify actual remote guarantees separately on authorized hardware. | [P03](benchmarks.md#p03-distributed-divergence-and-liveness), [P11](benchmarks.md#p11-recovery-equivalence-and-failure-injection), [P12](benchmarks.md#p12-asynchronous-writer-safety-and-performance), [P13](benchmarks.md#p13-scaffold-migration-and-integrations) |
| T36 | Migration path and consumer verification. `README.md`, `readme/`, `tests/`, `smoke_*` | T31, T33, T34, T35 | Migrate a legacy project, validate base and supported package combinations, compare historical artifacts and prove generated CLI examples. Document breaking changes and unsupported recovery paths. Existing RL regression suite remains green. | [P05](benchmarks.md#p05-configuration-preflight-and-sweeps), [P13](benchmarks.md#p13-scaffold-migration-and-integrations) |
| T37 | Release evidence and unresolved gates. `tests/`, `scripts/`, `readme/` | T36 | Publish an internal evidence matrix by backend, precision, topology and data source with raw results, accepted tolerances, remaining limitations and owners. Require physical multi-GPU evidence for distributed guarantees. Record package compatibility and rollback procedure before a separate release decision. | [P01](benchmarks.md#p01-trainer-baseline-and-execution-context)–[P13](benchmarks.md#p13-scaffold-migration-and-integrations) |

## Decision gates and deferred optimization

| Gate | Evidence needed | Decision if evidence is missing |
|---|---|---|
| T05 distributed diagnosis | First incompatible collective or last known operation before peer death, verified offline | Expose gaps and mark the cause unknown. Keep unsupported call sites visible. |
| T16 shared gradients | Independent reference for ownership, scaling and synchronization across overlapping windows | Reject unsafe overlap and explain the supported alternatives. |
| T22 cross-manager packing | Repeat P09 on target devices with small and large gathers | Retain manager-level scheduling and the reusable coordinator. |
| T25 data continuity | Demonstrate the next sample identities and randomness with actual loader and worker settings | Declare a weaker capability and refuse a strict resume. |
| T28 default staging | P12 fault injection, memory headroom and continued equivalence | Use synchronous persistence on unverified paths. |
| T31 adaptive coverage | P06 measures missed routes, ambiguous edges and latency | Keep partial-coverage labels and opt-in continuous tracing. |

Later candidates include time-based periodic schedules, synthetic stress suites,
cross-manager packing, independent node watchdogs, continuous deep tracing,
dynamic selection of GPU clone or bounded chunking, topology changes and
sharded recovery. Revisit each against the relevant protocol. Avoid arbitrary
config execution, general equation solving and duplicate legacy training engines.
