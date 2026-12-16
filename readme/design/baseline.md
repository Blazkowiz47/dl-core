# Ordinary training baseline

[T01](implementation-backlog.md#m1-operational-visibility-on-the-current-training-loop)
captures the 0.1.16 interfaces at `40a8429` and the CPU portion of
[P01 and P07](benchmarks.md). Use this inventory to check old consumers
during migration. For current APIs see the [package guide](../../README.md).

## Reproduce the comparison

From a prepared `dl-core` development environment, run

```bash
uv run --offline --no-sync python -m pytest -q tests/test_training_baseline.py tests/test_execution_context.py
uv run --offline --no-sync python scripts/benchmark_training_baseline.py > baseline.json
```

To replay just the original computation without changing the checkout, run

```bash
original=$(mktemp -d)
git archive 40a8429 src/dl_core | tar -xf - -C "$original"
PYTHONPATH="$original/src" uv run --offline --no-sync python scripts/benchmark_training_baseline.py --plain-only > original.json
```

The [harness](../../scripts/benchmark_training_baseline.py) reports the checkout
HEAD and hashes of imported sources so a replay can be distinguished from a
working-tree measurement. Keep the JSON with the run ID. It includes the exact
runtime versions, seed, input digest, losses, update trace, warmup, timings,
throughput, environment and any failure traceback. Raise `--repeats` for noisy
comparisons. A separate `tracemalloc` pass estimates retained Python bytes per
step and peak traced bytes. It excludes native tensor storage and cannot count
all transient allocations.

The fixtures call CPU backward and optimizer steps directly. No project,
dataset loader, tracker or checkpoint writer starts. A local generator with
seed 1729 draws integers from −8 through 8 and divides by eight. Each update
fits a constant vector to targets using half the mean squared Euclidean
distance, zero initialization and SGD with learning rate 0.25. The analytical
reference takes 75% of the old parameter plus 25% of the pooled target mean.
These equal-size batches and power-of-two divisors allow exact comparisons
in float64. The tiny batch is 4 × 1 and the wide batch is 32 × 4096.

| Fixture | Reference observations for the tiny batch |
|---|---|
| Ordinary, 10 batches | Initial loss 0.1953125. With accumulation four, the first two updates give 0.033203125 at step 4 and −0.00048828125 at step 8. Flushing gives −0.0198974609375 at step 10. Dropping leaves the step 8 value. |
| Alternating, 40 batches | The discriminator updates every four contributions and ends at −0.02491045743227005. The generator receives negated targets at steps 20 and 40, after every fifth successful discriminator update. Its only update gives −0.0703125 at step 40. |

The historical accelerator has one accumulation counter. The alternating
fixture therefore uses one CPU accelerator per disjoint parameter set.
This preserves a reference for testing shared implementations. It exercises
neither overlapping parameters nor overflow, clipping, EMA, variable loss
weights or distributed synchronization. The [regression tests](../../tests/test_training_baseline.py)
also remove an update and corrupt a parameter to verify detection.

## Timing observations

Linux x86-64, Xeon Gold 6438Y+, Python 3.11.13, CPU float64, one process,
one compute thread, 20 interop threads and zero loader workers. Each strategy
ran one warmup and five measured repeats in rotating order. Values are mean
microseconds per iteration for each repeat, excluding setup and drain.

Original source run `381f505b-283a-42d1-9fad-f38d1a52bca4`

| Workload | Five uninstrumented repeats (µs) | Median (µs) |
|---|---|---:|
| Tiny ordinary | 118.5, 114.8, 111.9, 110.0, 113.3 | 113.3 |
| Tiny alternating | 109.5, 107.5, 108.4, 106.7, 107.5 | 107.5 |
| Wide ordinary | 615.5, 608.7, 608.0, 611.1, 609.7 | 609.7 |
| Wide alternating | 658.6, 697.5, 654.5, 674.3, 718.0 | 674.3 |

Working-tree run `1fc0f1ae-876b-42af-8011-2b354b3717ca`, context SHA-256
prefix `b44d133170e7`. Entries show the median and range in µs.
Inactive binds a single component without a listener. Nested binds eight.
Logging appends all eight entry and exit pairs to an in-memory list.

| Workload | Plain | Inactive | Nested | Logging |
|---|---:|---:|---:|---:|
| Tiny ordinary | 112.6 (111.3–120.4) | 128.2 (125.3–133.9) | 150.8 (147.6–153.0) | 156.2 (152.1–161.7) |
| Tiny alternating | 109.4 (108.6–112.2) | 123.8 (122.7–124.2) | 147.2 (146.0–147.6) | 151.0 (150.0–152.3) |
| Wide ordinary | 619.6 (615.2–623.8) | 639.0 (636.6–645.6) | 670.8 (665.3–676.2) | 676.1 (667.0–681.8) |
| Wide alternating | 661.8 (655.9–663.6) | 684.4 (676.4–687.6) | 707.8 (703.7–717.6) | 715.0 (707.4–718.8) |

Against the matched plain repeats, median overhead for eight nested scopes
including Python context management was 33.7–34.2% on tiny batches and
7.0–8.5% on wide batches. These are local observations. Default instrumentation
still needs a performance budget on target hardware. All modes preserved the
loss sequence and update decisions. Maximum absolute and relative parameter
errors were zero. The wide generator had 40 positive zeros where the analytical
reference had negative zeros. All other parameter groups matched bitwise.
[Context tests](../../tests/test_execution_context.py) separately cover exceptions,
independent runs and asynchronous handoff.

## Migration inventory at 40a8429

- **Component identity.** `StandardTrainer(EpochTrainer)` used the first model
  config and a single optimizer and optional scheduler under runtime key
  `main`. Criterion and metric manager registry names were dictionary keys.
  The model took a batch dictionary and returned `logits` and `probabilities`.
  Each criterion consumed logits and `label`, returning `loss`. The sum and
  `<name>_loss` were reported. Successful steps drove the main scheduler.
  Generated projects inherited `StandardTrainer, IterationTrainer`.
- **Epoch order.** Training start, optional baseline test, epoch start,
  train start and end, validation and test start and end when due, epoch
  end, log, latest save, checkpoint callback, stop broadcast.
- **Iteration order.** Training start, optional baseline, cycle start, train
  window start, preprocessing and transfer, batch start, step, batch end,
  then advance global step and cursor. Close the reporting window at an
  accumulation boundary, run due evaluation, dispatch `on_iteration_end`
  (delegating to `on_epoch_end` by default), log, broadcast stop and flush
  queued checkpoints. A cycle could span several reporting windows.
  On completion both loops selected best then latest for `post_training`,
  persisted analysis, dispatched training end, cleaned up and dispatched
  training finalized.
- **Consumers.** Under each run, `final/checkpoints/{best,latest}.pth` serve
  selection and continuation. Auto-resume also scans
  `epoch_<n>/checkpoint.pth` and `iteration_<n>/checkpoint.pth`.
  Sweep tracking and `final/run_info.json` record paths to
  `final/metrics/{summary,history}.json` for local analysis and sync.
  Per-metric streams live in
  `final/metrics/series/`. Tracking callbacks consume window logs and
  checkpoint or finalization hooks. Evaluators select ordinary or EMA
  weights by model key.
- **Epoch payload.** The unversioned dictionary held `epoch`, `global_step`,
  `config`, `train_metrics`, `test_metrics`, `best_metric`,
  `epochs_no_improvement`, `models_state_dict` and
  `{criterion,optimizer,scheduler}_<name>_state_dict`. Optional entries
  included `scaler_state_dict`, `ema_state_dict`, `ema_models_state_dict`
  and nonempty `callback_states` keyed by `callback_<index>_<class>`.
- **Iteration payload.** `epoch` held the data cycle. Extra keys were
  `iteration`, `data_cycle`, `iteration_in_cycle`, `data_cycle_world_size`
  and `dataset_cycle_state`. Main-rank snapshots lacked complete rank-local
  RNG, pending gradients and prefetched samples. Treat exact continuation
  as unverified for these artifacts.
