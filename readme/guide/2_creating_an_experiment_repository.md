# Guide: 2. Creating an Experiment Repository

The experiment repository is the user-facing workspace built on top of
`dl-core`.

## Create It

From the `dl-core` checkout, create a sibling project and use the checkout
as its editable dependency.

```bash
uv run dl-init --name my-exp --root-dir ..
cd ../my-exp
uv add --editable ../dl-core
uv sync
```

Alternatively, in an empty target directory with `dl-init` available, run

```bash
uv run dl-init --root-dir .
```

Optional Azure dependency wiring, available when `dl-core[azure]` is installed:

```bash
uv run dl-init --name my-exp --root-dir . --with-azure
```

Optional local MLflow dependency wiring, available when `dl-core[mlflow]` is
installed:

```bash
uv run dl-init --name my-exp --root-dir . --with-mlflow
```

## What Gets Generated

```text
my-exp/
  AGENTS.md
  CLAUDE.md
  pyproject.toml
  configs/
    base.yaml
    base_sweep.yaml
    presets.yaml
  experiments/
    debug.yaml
    lr_sweep.yaml
    experiments.log
  scripts/
    temporary/
      README.md
      test_dataset.py
      preview_augmentations.py
      test_model.py
  src/
    bootstrap.py
    criterions/
      project_cross_entropy.py
    datasets/
      my_exp.py
    models/
      resnet_example.py
    trainers/
      my_exp.py
```

## Follow one batch

From `my-exp/`, check the generated project before connecting any data.

```bash
uv run dl-run --config experiments/debug.yaml --validate-only
uv run dl-smoke --config experiments/debug.yaml --synthetic
```

Start in `src/trainers/my_exp.py` and follow the names in `configs/base.yaml`.

1. The dataset class declares a sample with `image`, `label` and `path`.
   Synthetic smoke uses that declaration while the real reader is unfinished.
2. `forward_step` passes images to `self.models["classifier"]`. The local
   ResNet returns logits, probabilities and features.
3. `self.criterions["classification"]` receives logits and labels. The
   criterion returns a scalar tensor under `loss`.
4. `train_step` requests backpropagation and an update of the `classifier`
   optimizer. `validation_step` and `test_step` reuse the forward computation.
   The trainer loop passes the returned outputs and batch to metric managers.

The debug file extends the base config and shortens the run. Keep shared
settings in the base, including changes needed by the sweep. An iteration
counts one training batch per rank, even when accumulating gradients.

## Connect the real reader

In `src/datasets/my_exp.py`, implement `file_extensions`, `get_file_list`
and `transform`. Return a transformed sample per record. Keep image shape,
label indices and the declared output fields consistent. In `configs/base.yaml`
set `dataset.rdir`, the ordered `dataset.classes`, the matching class counts
and any changes to image dimensions or augmentations.

```bash
uv run dl-inspect-dataset --config experiments/debug.yaml
uv run python scripts/temporary/test_dataset.py --config experiments/debug.yaml
uv run python scripts/temporary/preview_augmentations.py --config experiments/debug.yaml --split train
uv run dl-smoke --config experiments/debug.yaml
```

The preview helper saves transformed images locally. Adapt it for other
image keys or normalization. Real-data smoke uses the selected split, so
also check validation and test if their preprocessing differs.

## Keep an experiment

Copy `experiments/debug.yaml` to a new filename in the same directory.
Set the desired budget and frequencies there. The filename stem supplies
the default run name. Validate that file, then pass it to `dl-run` when
ready to train. Record the configuration and purpose in
`experiments/experiments.log`.

For older scaffolds that import `dl_core.models.resnet.ResNet`, copy
`src/models/resnet_example.py` from a fresh project, import the class in
`src/models/__init__.py` and include `torchvision` in project dependencies.
See [migrating an existing project](4_migrating_training.md) for the
matching configuration and trainer changes.
