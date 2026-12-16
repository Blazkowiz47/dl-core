# Guide: 3. Local Components and Sweeps

The generated repository is set up so local wrappers register automatically.

## Local Component Defaults

In a scaffolded project named `my-exp`, the trainer and dataset register as
`my_exp`. The YAML gives each of the following instances its own runtime key.

| Component | Instance | Registered type |
| --- | --- | --- |
| Model | `classifier` | `resnet_example` |
| Criterion | `classification` | `project_cross_entropy` |
| Optimizer | `classifier` | `adamw` |
| Metric manager | `classification` | `generic` |

Use `uv run dl-core list model` to see registered model types. Access the
configured model as `self.models["classifier"]` in the trainer. If you change
an instance key, also update the trainer, optimizer ownership, EMA settings
and any presets or sweep paths that refer to it.

## How Registration Works

`dl-core` loads components in this order.

1. Import built-ins and installed runtime extensions.
2. Find the nearest project root containing `pyproject.toml` and `src/`.
3. Import `bootstrap.py` plus known component packages under `src/`.

That means your experiment package is loaded automatically when you run
`dl-run` or `dl-sweep` from inside the experiment repository.

## Adding New Local Components

Use the `dl-core` helper to generate thin local wrappers and stubs without
editing the package structure by hand.

Example:

```bash
uv run dl-core add trainer MyTrainer
uv run dl-core add metric_state LabelCount
uv run dl-core add metric error_rate
uv run dl-core add augmentation Custom1
uv run dl-core add callback EpochLogger
uv run dl-core add sampler PassThroughSampler
uv run dl-core add optimizer MyOptimizer
uv run dl-core add scheduler MyScheduler
uv run dl-core add dataset LocalDataset
uv run dl-core add dataset FrameDataset --base frame
uv run dl-core add dataset TextDataset --base text_sequence
uv run dl-core add dataset ActDataset --base adaptive_computation
uv run dl-core add dataset TarDataset --base tar_shard
```

Supported component types:

- `augmentation`
- `callback`
- `criterion`
- `dataset`
- `executor`
- `metric`
- `metric_manager`
- `metric_state`
- `model`
- `optimizer`
- `sampler`
- `scheduler`
- `trainer`

The command creates the right component package on demand under `src/` and
normalizes the module name for you. Generated components register under the
normalized name and also keep the original provided name as an alias when it
differs.

The generated `error_rate` metric reads the finalized classification matrix.
Try it by setting `metric_managers.classification.metrics` to
`[accuracy, f1, error_rate]`. It emits `misclassification_rate` as a fraction.
The separate `LabelCount` example shows how to accumulate a new state.
A state only contributes when a metric requests one of its outputs.

## Writing local components

Start from the generated method stub and implement only the behavior the
component needs. Match a nearby component before introducing a new pattern.
Keep the implementation local and direct when it remains readable.

- Avoid pass-through helpers and wrapper classes that add no behavior.
- Do not extract one-off logic into a helper unless it is reused more than
  twice or represents a distinct operation that benefits from independent
  testing.
- Do not add configuration options until the component has a real use for
  them.
- Keep component-specific behavior in the component until multiple components
  need the same abstraction.

For models based on `BaseModel`, keep `compute_forward()` in three visible
stages when the architecture allows it:

```python
def compute_forward(self, batch_data: dict, **kwargs) -> dict:
    # 1. Retrieve and prepare inputs.
    inputs = batch_data["image"]

    # 2. Run the model elements in execution order.
    features = self.encoder(inputs)
    logits = self.classifier(features)

    # 3. Build and return the final output dictionary.
    probabilities = torch.softmax(logits, dim=1)
    return {
        "probabilities": probabilities,
        "logits": logits,
        "features": features,
    }
```

Keep losses, metric updates, logging, optimizer operations, and unrelated
state changes outside `compute_forward()`.

When documentation or an example names a PyTorch version, check the
[official PyTorch releases](https://github.com/pytorch/pytorch/releases) and
use the latest stable release. Label an older version as a compatibility pin,
and keep `torchvision` and `torchaudio` compatible with the selected release.

For dataset scaffolds, the available `--base` values depend on what is
installed in the current environment:

- plain `dl-core`: `base`, `frame`, `text_sequence`, `adaptive_computation`, `tar_shard`
- with `dl-azure`: adds `azure_compute`, `azure_streaming`,
  `azure_compute_frame`, `azure_streaming_frame`,
  `azure_compute_multiframe`, and `azure_streaming_multiframe`

The generated dataset stub includes the abstract methods required by the
selected base class so the implementation contract is visible immediately.

The built-in sampler shipped with `dl-core` is `label`, which balances samples
by a metadata key such as `label` or `attack` using either `undersample` or
`oversample`.

For non-dataset components, `--base` can point at a registered component such
as `metric_logger`, `standard`, `adamw`, or `cosine`, or a fully qualified
class path. Use `Trainer` for ordinary training and choose
the budget in YAML.

The built-in callback `dataset_refresh` can rebuild selected dataloaders as
a new training data cycle starts.

```yaml
callbacks:
  dataset_refresh:
    type: dataset_refresh
    trigger: data_cycle
    refresh_frequency: 1
    splits: [train]
```

The core dataset bases are intended for different data shapes:

- `base`: generic sample-level datasets
- `tar_shard`: tar archives with grouped sample members
- `frame`: grouped video-frame datasets
- `text_sequence`: tokenized text and sequence datasets with padded batching
- `adaptive_computation`: sample-level datasets with class-stream helpers for
  adaptive-time computation trainers

## Local Training

Use the generated `experiments/debug.yaml` for experiments with the data
reader or computation. It extends `../configs/base.yaml`. After implementing
the real reader, run the smoke checks and choose a fresh name for the
configuration you want to keep.

An existing project can preview refreshed generated guidance with
`uv run dl-init --refresh-agents --root-dir .`. The command shows a diff and
asks before replacing `AGENTS.md`; inspect custom and extension notes before
confirming. It does not regenerate other scaffold files.

```bash
uv run dl-run --config experiments/debug.yaml --validate-only
uv run dl-smoke --config experiments/debug.yaml --synthetic
uv run dl-smoke --config experiments/debug.yaml
cp experiments/debug.yaml experiments/baseline.yaml
uv run dl-run --config experiments/baseline.yaml
```

## Sweeps

The example sweep varies `optimizers.classifier.lr`. Check the generated
names and values before dispatch. The builder adds a seed suffix when the
template omits `${seed}`.

```bash
uv run dl-sweep experiments/lr_sweep.yaml --preview
```

To launch the runs, omit the preview flag.

```bash
uv run dl-sweep experiments/lr_sweep.yaml
```

For built-in local execution, Ctrl-C opens a menu of running jobs. Enter `2,3`
to stop those displayed rows, press Enter to continue, or press Ctrl-C again
to stop the whole sweep. Confirmed stops have status `stopped`, separately from
failures.

Local resume modes reuse the original run selection:

```bash
uv run dl-sweep experiments/lr_sweep.yaml --resume          # pending
uv run dl-sweep experiments/lr_sweep.yaml --resume-failed   # failed
uv run dl-sweep experiments/lr_sweep.yaml --resume-stopped  # stopped
uv run dl-sweep experiments/lr_sweep.yaml --resume-all      # all three
```

Choose one resume flag and omit `--overwrite`. Completed, running, and unknown
rows are excluded from automatic retries. Azure retains its existing resume
behavior. Custom `LocalExecutor.execute_run()` hooks retain their own dispatch
without this menu; customize `build_command()` to keep selective stopping. See
the [sweep reference](../technical/3_sweep_system.md) for signal handling,
cleanup, and exit codes.

Generated sweep configs are saved under:

```text
experiments/<sweep_name>/
```

The template `lr_${optimizers.classifier.lr}` gives `lr_0.001_seed_2025`
and `lr_0.0001_seed_2025`. Use distinct names for every combination and review
`sweep_tracking.json` in the generated directory for the run locations.
