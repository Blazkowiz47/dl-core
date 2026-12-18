# Migrating an existing training project

This guide takes a dataset-driven project from the 0.1.16 scaffold to the
ordinary `Trainer` API in this checkout. Keep reinforcement learning projects
on [their existing lifecycle](../technical/6_reinforcement_learning.md).
The example uses the project name `my-exp`, registered as `my_exp`.

## Preserve a reference

Keep the old project revision, lockfile, base and run configs, sweep tracker,
metric histories and checkpoints together. Choose a fresh run name for
migration checks. When comparing with an old run, record the class order,
data split, seed, effective batch size, number of successful updates and
metric units.

Generate a reference in a separate directory from the new `dl-core` checkout.
For example, if the older project is already named `my-exp`, run

```bash
reference=$(mktemp -d)
uv run dl-init --name my-exp --root-dir "$reference"
```

Compare the reference's `configs/`, `experiments/` and `src/` with your
project. Keep your actual reader and architecture. In a project beside
`dl-core`, use `uv add --editable ../dl-core` to select this checkout.
`dl-init --refresh-agents` only updates guidance after review. `dl-migrate`
does not rewrite a project or convert checkpoints.

## Give components stable names

Replace the corresponding sections in `configs/base.yaml`. Merging these
changes over the old mappings can leave both sets of components active.
Keep the singular `dataset.name`, `accelerator.type` and `trainer.my_exp`
selectors. This example reuses the built-in cross-entropy objective, so it
also works without copying the new project criterion.

```yaml
models:
  classifier:
    type: resnet_example
    variant: resnet18
    num_classes: 2

criterions:
  classification:
    type: crossentropy

optimizers:
  classifier:
    type: adamw
    models: [classifier]
    lr: 0.0001
    weight_decay: 0.01

trainer:
  my_exp:
    iterations: 100
    log_frequency: 20
    validation_frequency: 20
    checkpoint_frequency: 20
    test_frequency: 0

metric_managers:
  classification:
    type: generic
    metrics: [accuracy, f1, auc]

callbacks:
  checkpoint:
    type: checkpoint
    monitor: validation/accuracy
    mode: max
    save_best_only: true
  early_stopping:
    type: early_stopping
    monitor: validation/accuracy
    mode: max
    patience: 10
    min_delta: 0.001
```

Keep any additional loggers you use, with a `type` for each. The fresh
scaffold offers a separate editable `project_cross_entropy` criterion. To
use it, copy its module and package import from `src/criterions/` and change
`criterions.classification.type`. The built-in `crossentropy` expects one
logit per class. Check the loss and metric interpretation before using a
one-logit binary head.

| Inspect the old project for | Change in this example |
| --- | --- |
| `models.resnet_example` and implicit `self.models["main"]` | Use `models.classifier.type: resnet_example` and `self.models["classifier"]` |
| `ema.models: [main]` | Use `[classifier]` and update evaluation scripts that index exported weights |
| `optimizers.name` and `optimizers.lr` | Use `optimizers.classifier.type` and `optimizers.classifier.lr` |
| Flat scheduler | Use e.g. `schedulers.decay` with `type: cosine`, `optimizer: classifier` and a suitable `T_max` |
| Callback state keyed by implementation | Keep a stable instance ID and declaration order for each callback, including repeated types |

Legacy flat optimizer and scheduler selectors can still resolve, but a flat
`name: adamw` gives the optimizer the ID `adamw`. There is no implicit
`main` mapping. Declare the names explicitly before changing trainer code.

## Adapt the computation

Replace an `EpochTrainer` base or the old `StandardTrainer` and
`IterationTrainer` combination with `Trainer`. The `EpochTrainer` import
now aliases `Trainer`. The compatibility `IterationTrainer` retains
deferred legacy checkpoint saves. Use `Trainer` for manifest recovery.
Preserve your registration. With one unambiguous route, the inherited
step methods can handle the computation. For explicit routing, adapt
`src/trainers/my_exp.py` as shown below.

```python
from torch import Tensor

from dl_core.core import Trainer, register_trainer


@register_trainer("my_exp")
class MyExpTrainer(Trainer):
    def forward_step(self, batch_data: dict) -> dict[str, Tensor]:
        predictions = self.models["classifier"]({"image": batch_data["image"]})
        objective = self.criterions["classification"]({
            "logits": predictions["logits"],
            "label": batch_data["label"],
        })
        return {**predictions, "loss": objective["loss"]}

    def train_step(self, batch_data: dict, batch_idx: int) -> dict[str, Tensor]:
        with self.optimization_context("classifier"):
            outputs = self.forward_step(batch_data)
            self.backward(outputs["loss"])
        self.optimizer_step("classifier")
        return outputs

    def validation_step(self, batch_data: dict) -> dict[str, Tensor]:
        return self.forward_step(batch_data)

    def test_step(self, batch_data: dict) -> dict[str, Tensor]:
        return self.forward_step(batch_data)
```

- Put a direct loss calculation in a registered `BaseCriterion.compute_loss`.
  Declare `inputs`, accept the dictionary in the method and return a
  dictionary with a scalar tensor under `loss`. Keep the tensor attached
  through backpropagation. Remove scalar-only returns and early `.item()`.
- Declare the wrapper's transformed sample `outputs` and the model's
  `inputs` and `outputs`. Add shape and dtype metadata for synthetic smoke.
  See [contracts and logical batch size](../technical/1_configuration.md#data-and-computation-contracts).
- Remove manual metric updates and automatic scheduler stepping from the
  project step. The loop consumes returned predictions and labels. For
  multiple objectives, combine losses explicitly in `forward_step`. For
  alternating optimization, choose disjoint parameter owners and wrap each
  forward and backward in its optimizer's context. Count only successful
  updates when deciding whether another optimizer is due.
- If the mean loss excludes masked or ignored targets, pass its actual
  denominator as `weight=` to `self.backward`. A sample count only fits
  the simple per-sample mean shown here.

## Preserve timing and metric meaning

Choose exactly one of `iterations`, `epochs` or `optimizer_steps`. An
iteration counts a training batch per rank. With accumulation of four,
100 full batches give 25 updates if all succeed. To budget 100 successful
updates, set `optimizer_steps: 100` and, for multiple optimizers, supply
`reference_optimizer`. Check `final_accumulation` if the budget ends with
a partial window.

**Integer frequencies count iterations.** Replace a previous check every
two epochs with `validation_frequency: {every: 2, unit: epochs}`. For
evaluation and recovery, `0` schedules a final call and `null` disables
scheduled work. To omit the separate initial test when `test_frequency`
is zero, set `skip_baseline_eval: true`. Use `trigger: data_cycle` for
dataset refresh on shared cycle boundaries. Move custom periodic work to `on_scheduled(self, event)`
with a callback `frequency`. Keep collective work on `all_ranks`.

**Convert percentage thresholds when switching managers.** The legacy
standard classification manager reports percentages. The generic manager
reports accuracy, F1 and AUC as fractions. A historical accuracy of 92.5
corresponds to 0.925. An absolute `min_delta` of 0.1 percentage points
becomes 0.001. Keep loss thresholds and patience counts in their original
units. Label exported comparisons and convert only the percentage series.
Do not rank mixed units together. The generated manager selects accuracy and
F1. Add `auc` to keep an old `validation/auc` monitor. A single-class
evaluation makes AUROC undefined, so check valid observations before
interpreting early stopping or an absent best checkpoint.

## Update experiment and sweep files

Replace copied debug defaults with a small `experiments/debug.yaml`.

```yaml
extends: ../configs/base.yaml
dataset:
  batch_size: 4
trainer:
  my_exp:
    iterations: 3
    validation_frequency: 2
```

Review `configs/presets.yaml` as well as the sweep. The fresh project's
`training.quick`, `training.standard` and `training.long` presets set
`trainer.my_exp.iterations`. The bundled epoch presets for the built-in
trainer moved to `standard_training.*`. The bundled optimizer presets now
target `optimizers.classifier` and the scheduler presets bind
`schedulers.decay` to `classifier`. Adapt the paths if your IDs differ.

Update fixed values, grid paths, constraints, tags and tracking templates
together. In the sweep YAML, replace `optimizers.lr` and the old
`lr_{optimizers.lr}` template with named paths and interpolation.

```yaml
extends_template: ../configs/base_sweep.yaml
grid:
  optimizers.classifier.lr: [0.001, 0.0001]
tracking:
  run_name_template: "lr_${optimizers.classifier.lr}_seed_${seed}"
```

Use a new sweep filename when changing run identities. Resume depends on
the original selection and names. Keep the previous tracker intact.

## Verify the migration

Run these from the experiment root. Review deferred checks and unobserved
routes. The synthetic check runs disposable CPU steps, including updates.
Only the real reader can verify split sizes, preprocessing and collation.

```bash
uv run dl-run --config experiments/debug.yaml --validate-only
uv run dl-smoke --config experiments/debug.yaml --synthetic
uv run dl-inspect-dataset --config experiments/debug.yaml
uv run dl-smoke --config experiments/debug.yaml
uv run dl-smoke --config experiments/debug.yaml --split validation
uv run dl-sweep experiments/lr_sweep.yaml --preview
```

Before a comparison run, check the preview and promote the overrides to a
named file. After the run, compare the resolved settings, update counts,
evaluation points and converted metrics with the reference. Retain
`final/metrics/history.json`, `final/metrics/summary.json` and
`final/run_info.json` for analysis.

## Recovery and rollback

Treat the first migrated run as a new training history. Ordinary
`Trainer.continue_model` rejects legacy `.pth` files and selected weights.
For a warm start, first check the original architecture, preprocessing
and class order. If the old model is keyed as `main`, this optional method
in the project trainer transfers only the model weights. Point the path at
a trusted local export compatible with restricted loading.

```python
def setup_model(self) -> None:
    import torch

    super().setup_model()
    old = torch.load("weights/legacy.pth", map_location="cpu", weights_only=True)
    self.load_model_states({"models_state_dict": {
        "classifier": old["models_state_dict"]["main"],
    }})
```

Keep the original environment for continuing legacy runs. Use it to
export a plain state dictionary if the old payload needs custom classes.
Adapt the key lookup accordingly.

For new runs, `final/checkpoints/best.pth` is selected by the monitor.
Scheduled recovery publishes `latest.json` and complete generations under
`final/checkpoints/`. A restart needs the pointer or a committed manifest
and its matching payloads. Preserve the directory tree. Unpublished files
are insufficient. See [artifact paths and settings](../technical/1_configuration.md#recovery-and-artifacts).

Check strict recovery before relying on it.

- Keep the run identity, training configuration, component names and order,
  topology and dataset fixed. Changing world size or optimizer ownership
  invalidates the saved state.
- Each active split needs a sized, rewindable map-style loader, a supported
  sampler and standard batching. The standard sequential,
  random and distributed samplers are supported. For repeated shuffled
  passes in one cycle, give `RandomSampler` a dedicated generator.
  Streaming and unconsumed lookahead batches prevent strict replay.
  With workers, follow the [worker replay requirements](#worker-replay).
- Declare `recovery_capability()` as `"exact"` or `"replayable"` on the
  wrapper only after checking sample order, transforms and random state.
  The generated skeleton intentionally leaves this unverified.
- Preserve custom metric windows with `state_dict/load_state_dict`,
  callback state with `get_state/set_state` and extra trainer state with
  `get_recovery_state/load_recovery_state`. Use tensors and primitives
  compatible with restricted `weights_only=True` loading.

A successful write alone cannot prove reproducible continuation. Compare
the next batches, counters, optimizer updates and metrics against an
uninterrupted reference. To roll back, restore the previous project revision
and lockfile, select the matching package revision and resume from the
preserved legacy artifacts. Keep the new run directory separate.

### Worker replay

The ordinary `Trainer` recreates workers from the saved cycle-start seeds and
replays consumed training batches without executing model updates. Ordered
dispatch reconstructs prefetched samples. Restart time grows with the cursor.
Checkpoint storage includes small seed and topology records. Queue contents
and live worker processes stay out of the checkpoint.

Use the standard `BaseWrapper` loader for every active split. For example,
keep these values fixed throughout a run.

```yaml
dataset:
  num_workers: 4
  prefetch_factor: 2
  persistent_workers: false
```

The wrapper supplies a separate generator per split and `seed_worker`.
The worker seeds Python, NumPy and Torch, then calls the dataset's optional
`initialize_worker(worker_id, seed)`. The standard dataset forwards this to
the wrapper, which seeds the augmentation's Albumentations pipelines.
If your wrapper has a private random stream, initialize it on each worker.

```python
def initialize_worker(self, worker_id: int, seed: int) -> None:
    super().initialize_worker(worker_id, seed)
    self.rng = np.random.default_rng(seed)
```

If you override `build_dataset`, implement this hook on the returned dataset.
The hook runs only in worker processes. With zero workers, manage private
streams in the parent or use the captured global RNGs. Keep transforms and
collation free of unrecoverable side effects. Wall-clock randomness, changing
files and hidden mutable state can defeat replay even when setup checks pass.

Custom multi-worker loaders need ordered delivery, nonpersistent workers,
the framework initializer and a dedicated loader generator. A random sampler
can share its own loader's generator. Do not share generators between splits
or with model RNG. Keep worker count, process start method, initialization,
prefetch, batching and sampler settings unchanged for each split. The
distributed accelerator offsets worker seeds by rank and uses unpadded
evaluation shards.

Compare a restart against a continuous run beyond the prefetch window and
into the next cycle. After verification, declare the capability on the wrapper.

```python
def recovery_capability(self) -> str:
    return "replayable"
```

Older zero-worker checkpoints retain their existing checks. Generations
already marked unsupported remain ineligible. Start a fresh run to adopt
worker replay. [Benchmark results](../design/benchmarks.md#worker-replay)
distinguish input equality from floating-point differences after distributed updates.
