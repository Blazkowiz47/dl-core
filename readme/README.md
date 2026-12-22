# dl-core documentation

These guides describe the 0.1.19 source checkout. See the
[package README](../README.md) for setup and the
[release history](../RELEASES.md) for earlier versions.

- **Starting a project?** Follow the [checkout quick start](../README.md#quick-start)
  to try the generated classification route before connecting real data.
- **Updating a project?** See [Migrating ordinary training](./guide/4_migrating_training.md)
  for trainer APIs, component names, units, schedules and recovery limits.
- **Investigating a slowdown?** Enable [anomaly detection](./technical/1_configuration.md#performance-anomalies)
  before the run, then [read the incident history](./technical/2_entry_points.md#reading-the-incident-history)
  to compare batches, ranks and metric finalization.
- **Checking coverage?** See [Implementation status](./design/implementation-status.md)
  for tested combinations and outstanding validation.

## Companion Packages

- [`dl-azure`](https://github.com/Blazkowiz47/dl-azure): Azure execution and
  Azure dataset foundations
- [`dl-mlflow`](https://github.com/Blazkowiz47/dl-mlflow): local MLflow
  integration
- [`dl-robotics`](https://github.com/Blazkowiz47/dl-robotics): fast 2D MAPF
  environments, episode metrics, and GIF/MP4 artifacts
- [`dl-wandb`](https://github.com/Blazkowiz47/dl-wandb): Weights & Biases
  integration

## Structure

### 1. [`tldr/`](./tldr/1_install_and_verify.md)

Go here if you want the shortest path to a working setup.

- [Install and Verify](./tldr/1_install_and_verify.md)
- [Create and Run an Experiment](./tldr/2_create_and_run_an_experiment.md)

### 2. [`guide/`](./guide/1_getting_started.md)

Follow an experiment from scaffold through validation, execution and migration.

- [Getting Started](./guide/1_getting_started.md)
- [Creating an Experiment Repository](./guide/2_creating_an_experiment_repository.md)
- [Local Components and Sweeps](./guide/3_local_components_and_sweeps.md)
- [Migrating ordinary training](./guide/4_migrating_training.md)

### 3. [`technical/`](./technical/1_configuration.md)

Go here if you need the package internals, config reference, or extension
mechanics.

- [Configuration](./technical/1_configuration.md)
- [Entry Points](./technical/2_entry_points.md)
- [Sweep System](./technical/3_sweep_system.md)
- [Local Component Loading](./technical/4_local_component_loading.md)
- [Testing](./technical/5_testing.md)
- [Reinforcement Learning](./technical/6_reinforcement_learning.md)

## Ordinary training design and verification

- [Implementation status and remaining limits](./design/implementation-status.md)
- [Original interfaces, CPU fixtures and timings](./design/baseline.md)
- [Architecture and design decisions](./design/training-architecture.md)
- [Implementation backlog and acceptance criteria](./design/implementation-backlog.md)
- [Benchmark protocols and exploratory results](./design/benchmarks.md)

## Common Tasks

### Check a fresh scaffold without a dataset

Start in `dl-core/` and use the same checkout in the generated project.

```bash
uv sync --locked --extra dev
uv run dl-core list
uv run dl-init --name my-exp --root-dir ..
cd ../my-exp
uv add --editable ../dl-core
uv run dl-run --config experiments/debug.yaml --validate-only
uv run dl-smoke --config experiments/debug.yaml --synthetic
uv run dl-sweep experiments/lr_sweep.yaml --preview
```

`experiments/debug.yaml` already inherits `configs/base.yaml`. Static
validation checks known configuration and contract constraints. Synthetic
smoke exercises the trainer's actual steps with disposable CPU components.
Read the list of unobserved routes before relying on a passing check.
Sweep preview prints the expanded matrix without writing files.

### Inspect real data and run a named experiment

Implement the wrapper in `src/datasets/my_exp.py` and configure data paths,
class order and dimensions in `configs/base.yaml`. Real smoke defaults to
one training batch. The image preview is project-owned and can be adapted
to other formats.

```bash
uv run dl-inspect-dataset --config experiments/debug.yaml
uv run python scripts/temporary/preview_augmentations.py --config experiments/debug.yaml --split train
uv run dl-smoke --config experiments/debug.yaml
```

Create `experiments/baseline.yaml` with `extends: ../configs/base.yaml` and
any run overrides. The generated `Trainer` counts iterations by default.
[Choose one budget](../README.md#trainer-lifecycles) in iterations,
completed cycles or successful optimizer updates.

```bash
uv run dl-run --config experiments/baseline.yaml --validate-only
uv run dl-run --config experiments/baseline.yaml
```

### Inspect an existing run

Start in `artifacts/runs/<run_name>/` or
`artifacts/sweeps/<sweep_name>/<run_name>/`. Compare `config.yaml` (sanitized
declaration), `launch_config.yaml` (composed inputs) and
`resolved_config.yaml` (effective settings after loader preparation).
`config_sources.json` records where values came from.

- [Diagnose a training attempt](../README.md#diagnose-a-training-attempt)
- [Interpret suggested measurements and missing evidence](./technical/2_entry_points.md#suggested-next-measurement)
- [Select evaluated weights or restore training](../README.md#checkpoint-selection-and-recovery)
- [Preview, launch and resume sweeps](../README.md#sweep-preview-and-execution)
