# TLDR: Create and Run an Experiment

## 1. Create a sibling project

From a local `dl-core` checkout with the new trainer available, run

```bash
uv run dl-init --name my-exp --root-dir ..
cd ../my-exp
uv add --editable ../dl-core
uv sync
```

## 2. Check the generated project without a dataset

```bash
uv run dl-run --config experiments/debug.yaml --validate-only
uv run dl-smoke --config experiments/debug.yaml --synthetic
```

`experiments/debug.yaml` inherits `configs/base.yaml`. Follow one batch
from `src/datasets/my_exp.py` to the four steps in `src/trainers/my_exp.py`.
They call the model in `src/models/resnet_example.py` and the loss in
`src/criterions/project_cross_entropy.py`. The synthetic check exercises
the computation with disposable state. File discovery and real transforms
still need testing.

## 3. Connect real data

Implement file discovery and sample transformation in the dataset wrapper.
Update `dataset.rdir`, `dataset.classes` and the class counts in the base
config. Check that transformed samples satisfy the declared keys and shapes.

```bash
uv run dl-inspect-dataset --config experiments/debug.yaml
uv run dl-smoke --config experiments/debug.yaml
uv run dl-sweep experiments/lr_sweep.yaml --preview
```

The preview lists sweep combinations without launching jobs. The sweep
uses its own base config, so promote shared settings out of the debug file.

## 4. Run a named experiment

Copy the working overrides within `experiments/` so the relative base path
stays valid. Check the training budget, evaluation frequencies and output
name before launching.

```bash
cp experiments/debug.yaml experiments/baseline.yaml
uv run dl-run --config experiments/baseline.yaml --validate-only
uv run dl-run --config experiments/baseline.yaml
```

See [local components and sweeps](../guide/3_local_components_and_sweeps.md)
or [migrate an older project](../guide/4_migrating_training.md).
