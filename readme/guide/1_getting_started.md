# Guide: 1. Getting Started

Keep experiment code and data in a separate project. The commands below
start in the parent of a local `dl-core` checkout and create a sibling
project called `my-exp`. For an existing project, follow the
[migration guide](4_migrating_training.md).

## Step 1: Install the Package Repo

```bash
cd dl-core
uv sync
```

## Step 2: Verify the Built-In Components

```bash
uv run dl-core list
uv run dl-core list sampler
```

This confirms the package entrypoints work and the built-in registries are
populated. The sampler listing should include the built-in `label` sampler.

## Step 3: Run the Package Tests

```bash
uv run --extra dev pytest
```

## Step 4: Scaffold a Consumer Repository

```bash
uv run dl-init --name my-exp --root-dir ..
cd ../my-exp
uv add --editable ../dl-core
uv sync
```

The editable dependency selects the same checkout that generated the
scaffold. Keep project changes under `my-exp/`.

## Step 5: Check the Generated Repo

```bash
uv run dl-run --config experiments/debug.yaml --validate-only
uv run dl-smoke --config experiments/debug.yaml --synthetic
```

The first command checks configuration and component declarations. The
second exercises the trainer with generated samples. Neither requires the
real dataset. Continue with [the dataset and real-data checks](2_creating_an_experiment_repository.md)
before training.
