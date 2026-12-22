# deep-learning-core

Reusable deep learning framework core.

`deep-learning-core` contains the vendor-neutral training framework that can be reused
across many experiment repositories. It is intended to be the public base
package, while optional integrations such as Azure are layered on through
extras and companion extension packages.

Trainers own reusable optimization and rollout loops. Experiment repositories
own and register neural model architectures.

## What's New in 0.1.19?

- Ordinary trainers can [detect slow batches](#diagnose-a-training-attempt)
  during training, validation and testing. Set `diagnostics.profile.anomalies`
  to `true` to capture spikes and investigate recurring delays or sustained
  slowdowns. Detection is off by default.
- The offline report compares loader waits and metric finalization across
  ranks, even when validation shards have different sizes. It suggests what
  to measure next when the evidence is sufficient.
- New projects require `deep-learning-core>=0.1.19,<0.2`. Existing projects
  can keep their current configuration after upgrading.

See the
[implementation status](readme/design/implementation-status.md) for tested
environments and open validation gates. The optional integrations require
matching packages.

- `deep-learning-azure>=0.0.31,<0.1`
- `deep-learning-mlflow>=0.0.17,<0.1`
- `deep-learning-wandb>=0.0.18,<0.1`

The separate robotics integration remains at `deep-learning-robotics>=0.0.6,<0.1`.

Previous versions are recorded in the [release history](RELEASES.md).

## Install

Run the following command in `dl-core/` to install the development tools
and example image dependencies.

```bash
uv sync --locked --extra dev
```

For the published package, install from PyPI.

```bash
pip install deep-learning-core
```

The package keeps PyTorch accelerator selection with the consuming project.
With uv, the Linux development/test extra resolves CPU-only PyTorch wheels so
CI does not install CUDA dependencies.

Install WebDataset-backed tar support only when needed:

```bash
pip install "deep-learning-core[webdataset]"
```

Install with Azure support:

```bash
pip install "deep-learning-core[azure]"
```

Install with local MLflow support:

```bash
pip install "deep-learning-core[mlflow]"
```

Install with W&B support:

```bash
pip install "deep-learning-core[wandb]"
```

Install with multiple variants:

```bash
pip install "deep-learning-core[azure,wandb]"
```

Install in a `uv` project:

```bash
uv add deep-learning-core
```

`deep-learning-core` intentionally ships with the full public runtime
dependencies, including `torch` and `opencv-python-headless`. Generated
classification projects declare `torchvision` directly because their example
ResNet architecture belongs to the experiment repository. The Azure
extra pulls in `deep-learning-azure`, which pins the Azure package versions
used by the validated Azure packaging stack. The MLflow extra pulls in
`deep-learning-mlflow` for local MLflow tracking. The W&B extra pulls in
`deep-learning-wandb` and leaves the `wandb` package itself unpinned.

## Package Variants

- `deep-learning-core`: local training, local sweeps, local sweep analysis, and the
  experiment scaffold
- `deep-learning-core[azure]`: adds the public
  [`dl-azure`](https://github.com/Blazkowiz47/dl-azure)
  package for Azure execution and Azure dataset foundations
- `deep-learning-core[mlflow]`: adds the public
  [`dl-mlflow`](https://github.com/Blazkowiz47/dl-mlflow)
  package for local MLflow integration
- `deep-learning-core[wandb]`: adds the public
  [`dl-wandb`](https://github.com/Blazkowiz47/dl-wandb)
  package for Weights & Biases integration
- [`deep-learning-robotics`](https://github.com/Blazkowiz47/dl-robotics):
  adds fast scalar and vector 2D MAPF environments, metrics, and episode media
  as a separately installed companion package

The extension packages stay separate so the base package remains reusable and
vendor-neutral.

You can also install the companion packages directly when you want a specific
integration without using extras:

```bash
pip install deep-learning-azure
pip install deep-learning-mlflow
pip install deep-learning-robotics
pip install deep-learning-wandb
```

## Scope

- Base abstractions and registries
- Built-in accelerators, callbacks, criterions, metrics, and schedulers
- The standard trainer and standard dataset flow
- Episode-driven tabular, DQN, PPO, SAC, and Dreamer training
- Built-in augmentations
- Local execution and sweep orchestration
- Local sweep analysis from saved artifact summaries
- Experiment repository scaffolding via `dl-init`

## Out Of Scope

- Azure ML wiring unless the Azure extra is installed
- Workspace or datastore conventions
- Experiment-specific datasets, models, and trainers
- User-owned configs and private data

## How a supervised training step works

The generated classification trainer routes `batch_data["image"]` to
`self.models["classifier"]`. Its `forward_step` passes `logits` and `label` to
`self.criterions["classification"]` and returns predictions and a scalar
`loss`. The training step calls `self.backward` inside the optimizer's scope
and requests an update with `self.optimizer_step("classifier")`. Validation
and test reuse the forward route without backward or parameter updates.

![The trainer routes inputs to the model and criterion, coordinates updates through the accelerator and sends outputs to metrics and callbacks.](readme/training-flow.svg)

The diagram shows a classification example. The trainer chooses which batch
fields to pass and how to combine multiple objectives. The loop sends step
outputs and the batch to the generic metric manager, which can use logits or
probabilities. It accumulates observations separately by split. The generated
accuracy and F1 values are fractions. Check units before reusing historical
thresholds. A scheduler follows successful optimizer updates by default.

## Quick Start

From the `dl-core/` checkout, create a sibling project and use the same local
source for its commands. This keeps the generated scaffold and runtime in sync.

```bash
uv run dl-core list
uv run dl-init --name my-exp --root-dir ..
cd ../my-exp
uv add --editable ../dl-core
uv run dl-run --config experiments/debug.yaml --validate-only
uv run dl-smoke --config experiments/debug.yaml --synthetic
uv run dl-sweep experiments/lr_sweep.yaml --preview
```

These checks work before you implement the dataset wrapper.

| Command | What it checks |
|---|---|
| `dl-run --validate-only` | Checks ordinary training settings, registry metadata, contracts and known conflicts without constructing a model or dataset. Reports deferred checks. |
| `dl-smoke --synthetic` | Generates deterministic samples from the wrapper's contract, then runs disposable CPU steps for train, validation and test. Reports observed and unobserved routes. Missing metadata is an error. |
| `dl-sweep --preview` | Resolves and checks the expanded grid, including run names and dispatch fields. Prints a table without creating run files. |

Use `--split train`, `--split validation` or `--split test` to limit smoke to
one split. Omitting `--synthetic` reads real data and defaults to train.
Smoke can perform a real optimizer step on temporary components. It disables
tracking and callbacks and uses a temporary artifact directory.

## First Run Workflow

1. Read `AGENTS.md` and the generated `src/trainers/my_exp.py`. `CLAUDE.md`
   points to the same guidance. The model is in `src/models/resnet_example.py`
   and the criterion is in `src/criterions/project_cross_entropy.py`.
2. Implement file discovery and transforms in `src/datasets/my_exp.py`.
   Match its sample contract to your data. Set `dataset.rdir`, class order,
   class counts and image dimensions in `configs/base.yaml`. Set `seed` and
   `deterministic` there for shared defaults.
3. Reuse `experiments/debug.yaml`. It already extends `../configs/base.yaml`
   and overrides the batch size, iteration count and check frequencies.
   Inspect a real batch and your augmentations before starting a run.

```bash
uv run dl-inspect-dataset --config experiments/debug.yaml
uv run python scripts/temporary/test_dataset.py --config experiments/debug.yaml
uv run python scripts/temporary/preview_augmentations.py --config experiments/debug.yaml --split train
uv run python scripts/temporary/preview_augmentations.py --config experiments/debug.yaml --split validation
uv run python scripts/temporary/test_model.py --config experiments/debug.yaml
uv run dl-smoke --config experiments/debug.yaml
```

For a run worth keeping, create `experiments/baseline.yaml` with the following
contents and add any experiment-specific overrides.

```yaml
extends: ../configs/base.yaml
```

```bash
uv run dl-run --config experiments/baseline.yaml --validate-only
uv run dl-run --config experiments/baseline.yaml
```

Use distinct names for independent runs. New local runs write to
`artifacts/runs/<run_name>/` or `artifacts/sweeps/<sweep_name>/<run_name>/`.
Use those concrete directories directly. Each run records its configuration
in stages.

| File | Contents |
|---|---|
| `config.yaml` | Sanitized original declaration, including inheritance when present |
| `launch_config.yaml` | Composed launch inputs with any outstanding runtime references |
| `resolved_config.yaml` | Effective settings after preparing the loaders and resolving the training plan |
| `config_sources.json` | Source and dependency metadata for configuration values |

In an existing project, `uv run dl-init --root-dir .` adds missing files in
place. `uv run dl-init --refresh-agents --root-dir .` previews a replacement of
`AGENTS.md` only. Review the diff before confirming, especially if you have
project-specific guidance. Neither command migrates your existing trainer.

## Sweep preview and execution

The example sweeps `optimizers.classifier.lr`. Its name template uses
`lr_${optimizers.classifier.lr}`. Add the varying fields needed to keep names
unique. A seed suffix is added when the template omits the seed.

The project presets `training.quick`, `training.standard` and `training.long`
set the generated trainer's budget to 5, 50 and 100 iterations respectively.
The bundled `standard_training` presets target `trainer.standard.epochs`.

```bash
uv run dl-sweep experiments/lr_sweep.yaml --preview
uv run dl-sweep experiments/lr_sweep.yaml --only "*seed_2025*"
uv run dl-analyze --sweep experiments/lr_sweep.yaml
uv run dl-sync --sweep experiments/lr_sweep.yaml --artifacts
uv run dl-analyze --sweep experiments/lr_sweep.yaml --compare latest
uv run dl-analyze --sweep experiments/lr_sweep.yaml \
  --metric test/accuracy --mode max \
  --metric test/f1 --mode max \
  --rank-method rank-sum
```

`--only` and `--skip` accept glob patterns for preview or launch. Use
`--export sweep_preview.csv` or `--export sweep_preview.json` to save the
expansion. `--dry-run` writes generated configs without launching runs.
A fresh launch saves a snapshot of the selected runs under `launch/` in
the generated config directory. Resume reads those inputs even if you
later edit a preset. Use a new sweep for new settings. If existing data
would be overwritten, a fresh launch requests confirmation. Use
`--overwrite` only for an intentional non-interactive replacement.

Local sweeps support four mutually exclusive resume modes:

| Flag | Runs to execute |
| --- | --- |
| `--resume` | Pending runs |
| `--resume-failed` | Failed runs |
| `--resume-stopped` | Stopped runs |
| `--resume-all` | Pending, failed, and stopped runs |

All four modes keep the original selection and run names and reject
`--overwrite`. Completed, running, and unknown runs are excluded. Historical
failures or unknown rows remain visible in the sweep history and do not change
the exit code of a successful local resume. An empty selection reports, for
example, `No pending runs to resume.` and exits successfully. Azure retains its
existing `--resume` behavior; the three additional modes require a local executor.
Sweep grids must use one executor name. Mixed names are rejected before filtering
or launching runs; `--executor local` explicitly selects local execution for the
whole grid.

During a built-in local sweep, press Ctrl-C to show the running jobs. Enter
comma-separated row numbers such as `2,3` to stop those jobs, or press Enter to
continue. Rows keep their displayed numbers while the menu is open; invalid input
stops nothing.
Running jobs continue while you choose, and new launches pause. Press Ctrl-C again
or enter `all` to stop the whole local sweep. Confirmed stops are recorded as
`stopped`, separately from `failed`; jobs that never started remain `pending`.

Selected jobs receive a graceful interrupt, followed by termination and a forced
stop if they do not exit within the grace periods. Process cleanup includes
descendants such as distributed workers. Console output is suppressed while
prompting, while each run's output is retained in `final/logs/sweep.log` under its
artifact directory. EOF or Ctrl-C in noninteractive execution stops all owned
runs. `dl-run` stops its single local job directly on the first Ctrl-C.

To customize local commands with selective stopping, override
`LocalExecutor.build_command()`. Existing `execute_run()` overrides keep the
shared sequential or process-pool dispatch and their returned results. That
dispatch path does not provide the selective menu; custom hooks control their
execution and cleanup.

Local sweep exit codes describe this command's claimed runs: `0` for completion
or no eligible runs, `1` for a failure, `3` for an unconfirmed result, and `130`
when the whole command is stopped. Selective stopping alone is not a failure.

`dl-inspect-dataset` preserves the configured split behavior, but forces
single-process loading so you can quickly verify split sizes and inspect one
collated batch without starting a trainer.

`dl-sync --sweep ... --artifacts` syncs tracked run outputs into the local repo.
Backends that already write local artifacts simply refresh the tracker paths.
Remote-backed integrations can download the run bundle and patch
`sweep_tracking.json` with the resolved local artifact paths.

`dl-analyze` defaults to ranking by `test/accuracy` with `max`. You can make
that explicit or override it with one or more `--metric` / `--mode` pairs and
choose `lexicographic`, `rank-sum`, or `pareto` ranking.

For Azure-backed sweeps, `dl-analyze` fetches only the requested metric
histories instead of downloading every tracked metric history. Those fetched
histories are cached in `experiments/<sweep_name>/analysis_cache.json`. Use
`--force` to ignore and refresh that cache. Reports are written under
`experiments/<sweep_name>/analysis/` as `v1.md`, `v2.md`, and so on unless you
pass `--name`. A matching JSON report is always written next to each Markdown
report, and `--compare latest` or `--compare v1` compares the current ranking
against a saved report.

## Trainer Lifecycles

`BaseTrainer` owns shared setup, components and default step methods.
`Trainer(BaseTrainer)` runs the ordinary data loop. `StandardTrainer` uses
the defaults for a single unambiguous model, criterion and optimizer.
Generated projects and `dl-core add trainer` subclass `Trainer` and show
`forward_step`, `train_step`, `validation_step` and `test_step` explicitly.
Override the route to select inputs for multiple components or combine
losses. Sequence and adaptive trainers specialize the same loop.
`EpochTrainer` aliases `Trainer`. `IterationTrainer` remains a compatibility
entry point for projects using deferred `latest.pth` saves.
See [Migrating ordinary training](readme/guide/4_migrating_training.md).

Instance names under `models`, `criterions`, `optimizers`, `schedulers`,
`metric_managers` and `callbacks` are the dictionary keys used at runtime.
`type` selects the implementation. For example, merge these settings into
the corresponding sections of the generated `my-exp` config.

```yaml
optimizers:
  classifier:
    type: adamw
    models: [classifier]
    lr: 0.0001
    gradient_accumulation_steps: 4
    max_grad_norm: 1.0

trainer:
  my_exp:
    iterations: 100
    log_frequency: 10
    validation_frequency: {every: 5, unit: optimizer_steps, optimizer: classifier}
    test_frequency: 0
    checkpoint_frequency: 20
    final_accumulation: flush
```

Choose exactly one positive budget. When changing units, remove
`iterations` from the base config or set it to `null` in the override.

| Budget | What counts |
|---|---|
| `iterations` | One consumed training batch per rank. This is the scaffold default. |
| `epochs` | Completed shared training cycles. Use a finite loader or set `steps_per_epoch` for an unbounded stream. |
| `optimizer_steps` | Successful updates of the sole optimizer or the specified `reference_optimizer`. Skipped updates do not count. |

Each optimizer accumulates its own contributions across cycles. The trainer
weights mean losses by logical batch size unless you pass `weight=` to
`backward`. Per-optimizer accumulation and clipping settings override the
accelerator defaults. Clipping follows normalization. Use disjoint parameter
sets or one optimizer with `param_groups`. At the budget limit, `flush` applies
partial windows and `drop` discards them. An optimizer budget never adds an
extra reference update.

Integer frequencies count iterations, even with an epoch budget. Zero means
final-only and `null` disables the operation. Use a mapping for another unit
or a list for multiple triggers. Overlapping triggers run once. A scheduler's
`interval` defaults to `optimizer_step`. Other choices are `iteration`,
`epoch`, `validation` with a monitor, and `manual`.

Validation may run with pending gradients. Each evaluation produces one
snapshot for logging, monitors and callbacks. Checkpoint selection, early
stopping and validation schedulers keep independent monitor state. Extra
validation calls leave the training log window intact.

## Checkpoint selection and recovery

| Goal | File under `final/checkpoints/` | How to use it |
|---|---|---|
| Evaluate or export the best model | `best.pth` or `best_<callback_id>.pth` for additional checkpoint callbacks | Load `checkpoint["models_state_dict"]["classifier"]` for the generated classifier. The saved weights match the evaluated parameters, including EMA when used for evaluation. |
| Resume ordinary training | `latest.json` or a committed `recovery_<id>/manifest.json` | Set `continue_model` under the active trainer to that path. Keep the generation directory and all its rank files together. |
| Inspect an older experiment | Legacy `latest.pth` or numbered checkpoints | Use the original model keys and the [migration guide](readme/guide/4_migrating_training.md) to identify available state. |

`checkpoint_frequency` schedules a recovery request. Capture can wait for a
nearby clean boundary or save pending gradients. Saving alone never forces an
update. The latest pointer advances after the generation is committed.
Use the top-level `recovery` section to bound deferral and choose synchronous
writes. Keep at least two generations for fallback.

```yaml
recovery:
  keep_last: 2
  max_delay_iterations: 4
  max_delay_seconds: 10
  asynchronous: false
```

Strict restore checks the configuration, component identities and topology.
Each active split needs a sized, rewindable map-style loader and a supported
sampler. Ordered, nonpersistent `BaseWrapper` workers can reproduce prefetched
batches by replaying the cycle from its original seeds. Keep worker count,
prefetch and data fixed on restart. Zero-worker loaders remain supported.

The scaffold leaves `recovery_capability()` undeclared. Return `"exact"` or
`"replayable"` only after testing sample order and transformations through
a restart. Check `final/checkpoints/recovery_capability_rank_*.json` at setup
and `capability.strict` in the committed manifest. See the
[worker replay guide](readme/guide/4_migrating_training.md#worker-replay)
and [measured restart costs](readme/design/benchmarks.md#worker-replay).

### EMA Checkpoints

Recovery captures trainer EMA state when enabled. Legacy full `.pth` exports
with `ema.save_in_checkpoint: true` include `ema_state_dict` and
`ema_models_state_dict` alongside `models_state_dict`. Use the key matching
the original model instance, often `main` in older projects. The selected
weights file already contains the evaluated parameters.

### Post-Training Checkpoint Hooks

On success the trainer calls `post_training(checkpoint_path)` with the result
of `select_checkpoint()` before persisting run analysis and finalizing
tracking. The default looks for `best.pth`, then a legacy `latest.pth`, and
can return `None`. Override it to select another monitor's weights.

## Diagnose a training attempt

Ordinary runs record rank-local events under
`diagnostics/attempt_<id>/ranks/rank_<global_rank>/` in the run directory.
Pass one attempt directory to the offline report command.

```bash
uv run dl-core diagnostics report artifacts/runs/baseline/diagnostics/attempt_123
```

Replace `attempt_123` with the recorded attempt name. Open `report.html`
to check the first observed incompatible collective, last entered operations,
missing ranks and coverage gaps. The tensor flow section also compares
producers when ranks execute the same calls. Adaptive profiling learns which
trainer and metric preparation operations feed losses, backward, metric states
and observed collectives. It keeps tracing those transformations and samples
other regions. Open `execution_graph.html` for evidence, timings and metric
windows. The graph and rank history share scope timestamps. The profiler
batches timing statistics while the recorder continues to publish critical
events immediately. A new branch can still be missed.
Set `diagnostics: {profile: false}` to keep recording without
profiling or `diagnostics: false` to disable both. The `compact` and
`delete` actions operate on a single attempt's diagnostics. See the
[diagnostics settings](readme/technical/1_configuration.md#diagnostics-and-profiling).

To investigate slow batches, enable detection before starting the run.
Keep the default `adaptive` profiling mode.

```yaml
diagnostics:
  profile:
    anomalies: true
    cuda: true  # Optional. Measure intervals on the current CUDA stream.
```

Each rank compares batch times with earlier, similar batches. After repeated
slow batches or a lasting slowdown, it collects extra detail for a few batches
and then stops. `report.html` shows up to 100 incidents with captured batches,
follow-up timing and possible interference between ranks. `report.json`
includes every recorded alert. When the evidence is strong enough, both also
[suggest what to measure next](readme/technical/2_entry_points.md#suggested-next-measurement).
Detection never changes your configuration or adds collectives. See
[performance anomalies](readme/technical/1_configuration.md#performance-anomalies)
for the exact rules and limits. CUDA intervals can include idle time.

Measure the cost on your workload before comparing runs with different
diagnostic settings. Small steps with many critical transformations can
approach detailed tracing costs. To compare policies locally, run
`uv run python scripts/benchmark_critical_paths.py`. For the added cost of
anomaly detection, run `uv run python scripts/benchmark_anomalies.py` from
the checkout. The [synthetic benchmark](readme/design/implementation-status.md#anomaly-detection-overhead)
shows why the extra timing matters most on very short steps.

## Scaffold integrations

If Azure support is installed, `uv run dl-init --with-azure` will
also scaffold Azure-ready config placeholders and `azure-config.json`.

If local MLflow support is installed,
`uv run dl-init --with-mlflow` will also scaffold an `mlflow`
callback block and local tracking defaults.

If W&B support is installed, `uv run dl-init --with-wandb` will also
scaffold a `wandb` callback block, W&B tracking defaults, and `.env.example`.

Select at most one explicit sweep tracker; Azure can still provide the executor
alongside W&B or local MLflow tracking. In-place init patches
supported existing config and bootstrap files while preserving their other
content; it never replaces a project-owned component file.

## Companion Packages

- [`dl-azure`](https://github.com/Blazkowiz47/dl-azure)
- [`dl-mlflow`](https://github.com/Blazkowiz47/dl-mlflow)
- [`dl-robotics`](https://github.com/Blazkowiz47/dl-robotics)
- [`dl-wandb`](https://github.com/Blazkowiz47/dl-wandb)

## Scaffold Commands

Each `dl-core add ...` command creates the new module and updates the matching
local package `__init__.py` export list under `src/`.

`uv run dl-core describe ...` now also shows a minimal YAML snippet for common
config-backed component types such as datasets, models, callbacks, optimizers,
and trainers.

Common local component scaffolds:

```bash
uv run dl-core add model MyResNet
uv run dl-core add trainer MyTrainer
uv run dl-core add trainer TextTrainer --base sequencetrainer
uv run dl-core add trainer MyPolicy --base rltrainer
uv run dl-core add callback MyMetrics
uv run dl-core add metric_manager MyManager
uv run dl-core add episode_manager MyEpisodeManager
uv run dl-core add sampler MySampler
uv run dl-core add optimizer MyOptimizer
uv run dl-core add scheduler MyScheduler
uv run dl-core add criterion MyLoss
uv run dl-core add augmentation MyAugmentation
uv run dl-core add metric_state sample_count
uv run dl-core add metric error_rate
uv run dl-core add executor MyExecutor
```

The `sample_count` state sums counts from `batch.label`. The separate
`error_rate` metric reads `classification.matrix` and returns
`misclassification_rate`. Add `error_rate` to the generic manager's
`metrics` list to use it. For trainer scaffolding the old
`--base epochtrainer` and `--base iterationtrainer` flags both select
`Trainer`. The active budget determines when that trainer stops.

See [Local Components and Sweeps](readme/guide/3_local_components_and_sweeps.md)
for component implementation rules and the recommended `compute_forward()`
structure.

Sweep scaffolds are supported too:

```bash
uv run dl-core add sweep DebugSweep
uv run dl-core add sweep AzureEval --tracking azure_mlflow
uv run dl-core add sweep MlflowBaseline --tracking mlflow
uv run dl-core add sweep WandbAblation --tracking wandb
```

Generated sweep files:

- live under `experiments/`
- extend `../configs/base_sweep.yaml`
- include runnable defaults in `fixed`
- start with `grid: {}`
- default the tracker experiment destination to the repository root name unless
  `tracking.experiment_name` overrides it
- let the tracker derive sweep grouping from the filename unless
  `tracking.sweep_name` overrides it

Project-specific criterions, optimizers, and schedulers can still be added
later with `uv run dl-core add ...` when they are actually needed.

You can inspect registered components and built-in base classes directly from
the CLI:

```bash
uv run dl-core list
uv run dl-core list sampler
uv run dl-core list metric_manager --json
uv run dl-core describe dataset my_dataset --root-dir .
uv run dl-core describe model my_resnet --root-dir .
uv run dl-core describe class dl_core.core.FrameWrapper
uv run dl-core describe class dl_azure.datasets.AzureComputeMultiFrameWrapper
uv run dl-core describe dataset my_dataset --root-dir . --json
```

The built-in sampler list now includes `label`, which balances samples by any
metadata key using either `undersample` or `oversample`.

Example sampler config:

```yaml
dataset:
  sampler:
    label:
      key: attack
      mode: undersample
```

The describe command shows:

- resolved class and registered names
- constructor signature
- inheritance chain
- docstring
- declared properties
- class-level attributes
- public methods defined on the class

It does not discover instance attributes created dynamically inside `__init__`
without constructing the class.

Scaffolds can target a specific base when you need one:

```bash
uv run dl-core add dataset MyDataset
uv run dl-core add dataset FrameSet --base frame
uv run dl-core add dataset TextSet --base text_sequence
uv run dl-core add dataset ActSet --base adaptive_computation
uv run dl-core add dataset TarSet --base tar_shard
uv run dl-core add callback EpochLogger --base metric_logger
uv run dl-core add metric_manager PadMetrics --base standard
uv run dl-core add optimizer AdamwWrapper --base adamw
uv run dl-core add scheduler CosineWrapper --base cosine
```

The built-in `dataset_refresh` callback rebuilds selected splits at epoch
start by default. To refresh on a shared training cycle, including a resumed
partial cycle, configure the data-cycle trigger.

```yaml
callbacks:
  dataset_refresh:
    trigger: data_cycle
    refresh_frequency: 1
    splits: [train]
```

Use `trigger: epoch` for the existing epoch behavior. `refresh_frequency`
counts the selected boundary; a frequency of two retains a selection for two
cycles. The initial or resumed cycle rebuilds its active selection even when
its number is between scheduled refreshes. Other splits retain their loaders.

`on_data_cycle_start(cycle, logs)` and `on_data_cycle_end(cycle, logs)` run on
every rank. Start callbacks run after the wrapper's cycle/epoch is set and
before the prepared loader's iterator is created. Callbacks run in config
order: put prefetch preparation before `dataset_refresh`, and callbacks that
inspect the rebuilt loader after it. End logs include `completed` and `reason`,
distinguishing exhaustion from a partial cycle at the end of training. Cycle
callback failures stop all ranks rather than disable a required refresh.

`TarShardWrapper.refresh_dataset(split)` clears resolved and sampled source
lists and shard progress for that split. Its next `get_split()` calls the
concrete `build_shard_sources(split)` again. Quotas, frozen selections, and
bounded pools remain the concrete wrapper's responsibility. Workers finish
before retired datasets and their cache reservations are released. Refresh
preserves optimizer state and accumulated gradients.

Wrappers can override `get_data_cycle_state()` and
`restore_data_cycle_state(state)` to persist a fixed candidate pool or inventory
identity. State must be serializable, identical across ranks, and free of
credentials or process-local resources. Tar wrappers record logical train
shard identities and available ETags, hashes, and sample counts without signed
URL queries. Resume checks the rebuilt state and requires the same world size;
selection changes raise before training. Reproducing sample order also requires
the same seeds, reader settings, and deterministic selection/transform behavior.

When `dl-azure` is importable, the dataset scaffold also exposes Azure bases:

```bash
uv run dl-core add dataset AzureFrames --base azure_compute_frame
uv run dl-core add dataset AzureSeq --base azure_compute_multiframe
uv run dl-core add dataset AzureStream --base azure_streaming
uv run dl-core add dataset AzureStreamSeq --base azure_streaming_multiframe
uv run dl-core add dataset AzureTar --base azure_streaming_tar
```

Plain `deep-learning-core` currently exposes dataset bases for:

- `BaseWrapper`
- `FrameWrapper`
- `TextSequenceWrapper`
- `AdaptiveComputationDataset`
- `TarShardWrapper`

`TextSequenceWrapper` adds sequence-aware batch padding for tokenized inputs.
`AdaptiveComputationDataset` adds per-class sample stream helpers for
adaptive-time computation trainers. Multiframe dataset bases are still
provided through `dl-azure`.

`TarShardWrapper` uses the optional `webdataset` package to stream members such
as `sample.png` and `sample.json` as one grouped sample. Project wrappers
implement `transform()` and receive the grouped bytes in
`file_dict["members"]`. WebDataset performs shard/sample shuffling and splits
the shard stream between distributed ranks and DataLoader workers.

Explicit `dataset.shards` are optional. Project wrappers can construct paths and
weights together:

```python
from dl_core.datasets import TarShardWrapper


class MobaiTarWrapper(TarShardWrapper):
    def build_shard_sources(self, split: str) -> list[dict]:
        return [
            {
                "name": "bonafide",
                "weight": 0.5,
                "shards": self.find_bonafide_shards(split),
            },
            {
                "name": "replay",
                "weight": 0.3,
                "shards": self.find_replay_shards(split),
            },
            {
                "name": "print",
                "weight": 0.2,
                "shards": self.find_print_shards(split),
            },
        ]
```

Each shard may be a path string or a metadata dictionary containing `path`.
Positive-weight sources are passed to WebDataset `RandomMix`. The weights are
probabilistic rather than an exact within-batch composition and are most useful
with a resampled iteration-based training stream.

With `Trainer`, each rank consumes one local batch per iteration. Shorter
training ranks replay their current selection until every rank has completed
a pass. Replayed batches count toward the budget. An endless stream needs an
explicit boundary to advance the cycle. A rank without any valid training
batches fails the shared run. Empty batches from skipped transforms advance
neither the iteration count nor the cycle cursor.

Validation and test consume the available samples without replay or padding.
The generic metric manager combines compatible state reductions and gathers
observations when required. A rank may have zero observations. For the legacy
standard manager use `gather` mode with unequal counts. Keep custom distributed
collectives out of per-batch evaluation code because ranks may make different
numbers of calls.

Missing grouped members raise by default. With `strict_pairs: false`, those
samples are skipped with a warning, so realized sample counts may differ from
shard inventories or project-specific quotas. Other transform errors still
raise unless the project handles them explicitly.

### Indexed plain tar utilities

Concrete wrappers opt in by calling `build_indexed_dataset(data, split)` from
their `build_dataset()` implementation. It returns an `IndexedTarDataset` that
uses the existing `transform(file_dict, split)` contract. It supports plain
`.tar` files; members can have different sizes. Data stays in the tar, and the
reader seeks to indexed member offsets without extracting or decoding the
whole shard into memory.

```python
from dl_core.datasets import TarShardWrapper


class IndexedImages(TarShardWrapper):
    def build_dataset(self, data: list[dict], split: str):
        return self.build_indexed_dataset(data, split)

    def transform(self, file_dict: dict, split: str) -> dict:
        return {
            "image_bytes": file_dict["members"]["jpg"],
            "metadata_bytes": file_dict["members"]["json"],
        }
```

`num_workers` is the total worker pool shared across selected shards. With
four shards and eight workers, those eight workers can read samples from any
of the four shards. Each process opens its own bounded set of file handles.
Indexes are reused until the local tar's identity, size, or modification time
changes. Indexed utilities use PyTorch and the Python standard library; they
do not require the optional WebDataset package.

```yaml
dataset:
  num_workers: 8
  track_shard_progress: true
  indexed_tar:
    index_dir: /mnt/localssd/tar-indexes  # null disables persistent indexes
    index_workers: 4                   # Startup indexing; 1 runs sequentially
    max_open_shards: 8                 # Per worker
    replacement: false                # Visit each selected sample at most once
```

`index_workers` controls index construction before the DataLoader starts.
It is independent of `num_workers` and any consumer's `preparation_workers`.
Valid indexes are reused without starting a pool; cache misses use spawned
processes when more than one worker is available. `LOCAL_WORLD_SIZE` reduces
the pool per local rank, and file locks cap simultaneous builds across processes
sharing `index_dir`. Use the same directory and worker limit on each rank;
independent directories have independent limits. One worker scans sequentially
in a background thread so the parent can report progress and handle Ctrl-C.
Standalone Python scripts using multiple indexing workers need the usual
`if __name__ == "__main__":` entry-point guard.

At INFO level, indexing logs start, progress at roughly five-second intervals,
and completion with shard counts, cache hits, builds, and elapsed time. Direct
`IndexedTarDataset` users can pass `index_workers`, `logger`, and `index_label`;
`dataset.index_stats` exposes `shards`, `cached`, `built`, `workers` (per rank),
and `seconds`. Existing version-1 index caches remain compatible.

Finite indexed mixing visits all selected samples by default; source weights
affect their ordering. Set `replacement: true` and `num_samples: 10000` for a
bounded weighted repetition pass. Source probability is independent of how
many samples that source contains. `shuffle: false` gives ordered finite
reads. These options are independent of `webdataset` stream settings. The
built-in indexed sampler targets one GPU; concrete wrappers can supply their
own sampler through `build_batch_sampler()`.

Shard records can supply `sample_keys` to select an eligible subset before
sampling. Missing required members follow `strict_pairs`; a transform returning
`None` is omitted from its batch. An entirely skipped batch is `{}` and the
trainer should skip it. Use eligible counts when transforms can filter samples.

When `track_shard_progress` is enabled, the wrapper preserves a stable
`shard_id` in each transformed output. The trainer starts a pass with
`reset_shard_progress(totals)`, then calls
`record_shard_consumption(batch["shard_id"])` after completing each batch.
`get_shard_progress()` returns per-shard `consumed`, `total`, and `fraction`.
Unknown totals are `None`; finite budgets are required for repeated sampling.
Counters live in the owning training process and reset explicitly for a new
pass. Direct consumers can import `IndexedTarDataset`, `IndexedTarSampler`,
and `ShardProgress` from `dl_core.datasets`.

For storage integrations, hold reservations for the local files while their
dataset and workers are in use. See
[configuration and progress examples](readme/technical/1_configuration.md#indexed-plain-tar-reading).

## Releases

- `Publish TestPyPI` publishes to TestPyPI for release verification.
- `Publish` is the production workflow for PyPI.
- Trusted publishing is configured through GitHub Actions environments rather
  than long-lived API tokens.
- The publish action may upload digital attestations alongside the package.
  That is expected behavior from `pypa/gh-action-pypi-publish`.
- Package metadata keeps runtime dependencies unpinned, so the consuming
  environment resolves the latest compatible public releases.

## Documentation

- [Documentation index](readme/README.md)
- [Migrating ordinary training](readme/guide/4_migrating_training.md)
- [Implementation status and limits](readme/design/implementation-status.md)
- [Baseline fixtures and measurements](readme/design/baseline.md)
- [Training architecture](readme/design/training-architecture.md),
  [implementation backlog](readme/design/implementation-backlog.md) and
  [benchmark plan](readme/design/benchmarks.md)
- [GitHub Repository](https://github.com/Blazkowiz47/dl-core)

## License

MIT. See [LICENSE](LICENSE).

## Development Validation

```bash
uv run --extra dev pytest
uv run --extra dev ruff check src tests
uv run python -m compileall src/dl_core
uv build --no-sources
```
