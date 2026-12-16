# Welcome to the `dl-core` Documentation

This documentation is split into quick references, workflow guides, and
technical notes. The goal is the same as in the original framework repo, but
focused on the extracted package and the experiment-repo workflow around it.

See the [package README](../README.md) for the current release and its changes.
Previous versions are recorded in the [release history](../RELEASES.md).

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

Go here if you want a workflow-oriented explanation of how `dl-core` is meant
to be used from an experiment repository.

- [Getting Started](./guide/1_getting_started.md)
- [Creating an Experiment Repository](./guide/2_creating_an_experiment_repository.md)
- [Local Components and Sweeps](./guide/3_local_components_and_sweeps.md)

### 3. [`technical/`](./technical/1_configuration.md)

Go here if you need the package internals, config reference, or extension
mechanics.

- [Configuration](./technical/1_configuration.md)
- [Entry Points](./technical/2_entry_points.md)
- [Sweep System](./technical/3_sweep_system.md)
- [Local Component Loading](./technical/4_local_component_loading.md)
- [Testing](./technical/5_testing.md)
- [Reinforcement Learning](./technical/6_reinforcement_learning.md)

## Proposed changes to ordinary training

These planning documents describe future behavior. Use the guides above for
the current release.

- [Architecture and design decisions](./design/training-architecture.md)
- [Implementation backlog and acceptance criteria](./design/implementation-backlog.md)
- [Benchmark protocols and exploratory results](./design/benchmarks.md)

## Common Tasks

### Verify the package

```bash
uv run dl-core list
```

### Scaffold a new experiment repository

```bash
uv run dl-init --name my-exp --root-dir .
```

To scaffold the current directory in place:

```bash
uv run dl-init --root-dir .
```

### Run a local training job

```bash
uv run dl-run --config configs/base.yaml --validate-only
cp configs/base.yaml experiments/debug.yaml
uv run dl-run --config experiments/debug.yaml --validate-only
uv run dl-run --config experiments/debug.yaml
```

Generated `configs/base.yaml` files include root-level `seed` and
`deterministic` defaults so reproducibility can be controlled explicitly. Keep
concrete single-run configs under `experiments/`, including debug runs.

### Smoke-check generated dataset and model helpers

```bash
uv run python scripts/temporary/test_dataset.py
uv run python scripts/temporary/preview_augmentations.py --split train
uv run python scripts/temporary/preview_augmentations.py --split validation
uv run python scripts/temporary/test_model.py
```

The preview is a project-owned image starter; adapt its rendering to your
wrapper. The generated trainer counts one iteration per training batch.

### Run a sweep

```bash
uv run dl-sweep experiments/lr_sweep.yaml
```
