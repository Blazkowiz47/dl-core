# Technical: 2. Entry Points

`dl-core` exposes several console entrypoints.

Installed integrations register runtime components through the
`dl_core.runtime_extensions` entry-point group. Each entry points to an
importable module whose import registers its components; `load_builtin_components()`
loads these modules before config resolution. Project bootstrap imports remain
supported but are not required for installed integrations.

## `dl-core`

Creates local component scaffolds inside an experiment repository and lists or
describes registered components. `dl-core describe ...` now also includes a
minimal YAML snippet when the component has a direct config shape.

```bash
uv run dl-core list
uv run dl-core list sampler
uv run dl-core describe criterion crossentropy
uv run dl-core add trainer MyTrainer
uv run dl-core add metric_state LabelCount
uv run dl-core add augmentation Custom1
uv run dl-core add dataset LocalDataset
uv run dl-core add dataset FrameDataset --base frame
uv run dl-core add dataset TarDataset --base tar_shard
uv run dl-core add callback EpochLogger --base metric_logger
uv run dl-core add optimizer AdamwWrapper --base adamw
```

Useful flags:

- `--json` on `dl-core list`
- `--root-dir` on `dl-core list`
- `--base` for selecting a non-default scaffold base
- `--root-dir`
- `--force`

Dataset scaffold bases:

- plain `dl-core`: `base`, `frame`, `text_sequence`, `adaptive_computation`, `tar_shard`
- with `dl-azure`: `azure_compute`, `azure_streaming`,
  `azure_compute_frame`, `azure_streaming_frame`,
  `azure_compute_multiframe`, `azure_streaming_multiframe`

Non-dataset component scaffolds can also use `--base` with a registered
component name such as `metric_logger`, `standard`, `adamw`, or `cosine`,
or with a fully qualified class path.

Default-base scaffolds for augmentations, metrics, metric states, metric managers,
criterions, models, and executors now include ready-to-edit method stubs
instead of empty wrapper subclasses.

Built-in callback bases include `metric_logger` and `dataset_refresh`.

### Diagnostics for one training attempt

Local distributed launches and Azure submissions generate a fresh attempt
ID. Elastic restarts append a restart counter to generated IDs. For an
external launcher that reuses rendezvous settings, set `DL_CORE_ATTEMPT_ID`
to the same fresh ID on every rank. An explicit `runtime.attempt_id` takes
precedence. Reusing an explicit ID can cause a directory collision.

Worker logs include the active rank, phase, iteration and component when
available. Use the attempt and invocation IDs to find the corresponding
event in that rank's timeline.

Set `ATTEMPT` to the directory ending in `diagnostics/attempt_<id>` under
the run directory. To regenerate the report from the recorded rank histories,
run

```bash
uv run dl-core diagnostics report "$ATTEMPT"
```

Inspect `report.html`, `report.json` and `timeline.json` in that directory.
The page links to the other files. Read entry, return and failure events
separately. Different evaluation batch
counts can be valid. Missing events or incomplete histories limit conclusions
about the cause of a stall. Native DDP collectives, compiled operations
and cached aliases can be absent from the recording. Allow disk space for
the decoded timeline and the temporary SQLite index used to compare ranks.

Check `report.json` under `tensor_flow` for producer differences, unresolved
observations and mismatched routes. The comparison uses phase, evaluation,
iteration, normalized invocation order and dictionary keys. It reports
producer evidence separately from collective mismatches. Unknown, ambiguous
and mutated origins do not count as matches. When an evaluation has repeated
iterations, the report compares the observed producer sets for that window
instead of pairing local batch numbers. It flags windows exceeding 256
distinct patterns per rank as truncated. Intentional rank-specific branches
can produce genuine differences.

The compressed timeline includes a path reference per profiled step and
named metric windows. The decoded timeline expands these definitions.
`execution_graph.html` retains bounded examples and shows the tracking
summary and metric state updates. Packed metric collective events include
the evaluation and contributing field names. For a blocked in-step call,
inspect the last collective input record when available. A process can
stop before its current path or outstanding history block is written.

The other actions are `compact` to repack history and `delete` to remove
an attempt. Only maintain a completed attempt after checking its path and
preserving any evidence you need.

#### Reading the incident history

With [anomaly detection](1_configuration.md#performance-anomalies) enabled,
`report.html` has a "Performance anomalies" section. The same data is in
`report.json` under `anomalies`, which is `null` when nothing was recorded.

Open an incident to see

- the alert, with the observed time, the reference and the slow limit
- similar batches up to the alert and in the follow-up, with their medians
- the captured batches side by side, including CUDA timings that arrived later
- collectives at the alert's training iteration, matched by group sequence
- the record numbers (`seq`) of the full rows in `timeline.json`

An investigation ends in one of these states.

| Status | Meaning |
| --- | --- |
| `closed` | The follow-up is complete. A match may still not have been captured. |
| `incomplete` | It ended early. The reason is `phase`, `evaluation`, `session` or `error`. |
| `interrupted` | No closing record exists because the rank stopped or is still running. |
| `unrecorded` | The rank finished, but the closing record was lost. |

A `pending` CUDA marker has no recorded result, for example after the process
was killed. If the report cannot find the batch for a late result, it counts
the result under `unmatched_cuda`.

`possible_interference` lists investigations on other ranks that may have been
collecting detail while an incident's evidence was recorded. Check it before
drawing conclusions about the cause.

- In training, it covers every iteration from the first to the last batch
  behind the alert, and from the first to the last captured batch. Similar
  batches can be far apart, so the batches between them count too. Ranks that
  started collecting after this alert are included.
- In validation and test, it covers the whole evaluation.
- An investigation without a recorded end counts as still running.

`null` means that the overlap is unknown. An empty list only means that no
recorded investigation overlaps. Records can still be missing for ranks in
`uncertain_ranks`, or for ranks whose entry under `suppressed` is `null`.

Ranks are matched by training iteration, evaluation ID and collective order.
Their clocks are never compared. Evaluation batches are not paired across
ranks, so uneven batch or sample counts are not errors. Collective times
include waiting for peers. Those marked `submission_only` cover the host call
and can miss device work.

`uncertain_ranks` lists ranks with missing or damaged records. Their alerts or
watched batches may be absent from the report. For a stopped run, also check
the last entered call of each rank and the first observed divergence on the
same page. The page shows up to 100 incidents, investigations first, while
`report.json` contains all recorded ones. Both cover the latest 100
evaluations and any earlier ones with alerts.

#### Suggested next measurement

Each incident has a `suggestion`. It names one measurement to run next, or says
why the evidence is too weak for one. It is a starting point for your own check
and does not prove a cause. Nothing is run or changed for you.

For a `repeated` alert, the captured slow batch is compared with the normal
batch before it. A suggestion needs one part to explain at least half of the
added time.

| `measurement` | What took longer | What to measure |
| --- | --- | --- |
| `loader` | Waiting for the data loader | The loader alone, without the model |
| `preprocessing` | `preprocess_batch` | Preprocessing alone, on the same batches |
| `transfer` | The device transfer call | The transfer alone, synchronized on a GPU |
| `garbage_collection` | Python garbage collection | The generation and duration of each collection |
| `device` | The CUDA work interval | A few steps with `torch.profiler`, including CUDA |
| `cpu` | CPU work in the rest of the batch | CPU activity with `torch.profiler` |
| `waiting` | Waiting in the rest of the batch | What the training thread waits for |

A `drift` alert captures no normal batch. Only `loader` and
`garbage_collection` can be suggested for it, always with low confidence.

`message` explains the measurement. `source` lists the compared batches, the
share of the added time in each part and the record numbers in
`timeline.json`. The shares for garbage collection, CPU time and CUDA work
overlap the others. `limitations` lists what the evidence cannot show.
`confidence` is `medium` or `low`, and never high, because only one or two slow
batches are captured. It is `medium` when one part of a `repeated` slowdown
explains at least 80% and no other rank raised an alert at the same place.
`cpu` and `waiting` also need CUDA times for it.

Without a suggestion, `measurement` is `null` and `reason` is one of these.

| `reason` | Meaning |
| --- | --- |
| `insufficient` | There are no two captured batches that differ enough. This includes every `spike`. |
| `interrupted` | The investigation did not finish, or the recording of any rank did not. |
| `missing_records` | A rank is missing or has gaps in its records. |
| `suppressed` | The same rank has other alerts that were only counted. |
| `interference` | `possible_interference` lists another rank, or is `null`. |
| `unclear` | No part explains enough of the added time. |
| `malformed` | The evidence has missing or invalid values. |

Expect `suppressed` when a `repeated` slowdown continues for more than about
100 batches after its alert. Its later alerts fall in the 1,000 iteration pause
and are only counted. The captured batches are still shown, so you can compare
them yourself.

Expect `interference` when several ranks start investigations at about the same
time. This is common in distributed training, where ranks wait for each other
and slow down together. A `spike` on another rank collects no detail, so it
only lowers the confidence.

To use the same advice in your own tool, pass the plain dictionaries from
`report.json`. The function changes neither of them.

```python
import json
from pathlib import Path

from dl_core.performance import suggest_measurement

anomalies = json.loads(Path("report.json").read_text())["anomalies"]
if anomalies is not None:
    for incident in anomalies["incidents"]:
        print(suggest_measurement(incident, anomalies)["message"])
```

## `dl-init`

Creates a standalone experiment repository scaffold.

```bash
uv run dl-init --name my-exp --root-dir .
```

To initialize the target directory itself instead of creating a nested
subdirectory, omit `--name`:

```bash
uv run dl-init --root-dir .
```

Important arguments:

- `--name` (optional)
- `--root-dir`
- dynamically added extension flags such as `--with-azure`, `--with-mlflow`,
  and `--with-wandb` when the relevant extra package is installed

Only one explicit sweep tracking backend can be selected. Azure MLflow is the
default when Azure is selected without another tracker. Extensions can merge
settings, add named callbacks and select a tracking backend through the
scaffold API. In-place init preserves existing project-owned components.
Review the resulting config before running.

Use `uv run dl-init --refresh-agents --root-dir .` in an existing scaffold
to review a diff before replacing `AGENTS.md`. This leaves code and YAML
unchanged. The `dl-migrate` command is a placeholder. Follow the
[migration guide](../guide/4_migrating_training.md) for manual changes.

`dl-init-experiment` remains available as a compatibility alias for older
scripts.

## `dl-run`

Runs a single local training job through the local executor.

```bash
uv run dl-run --config experiments/debug.yaml --validate-only
uv run dl-run --config experiments/debug.yaml
```

Useful flags:

- `--show-registry`
- `--validate-only`
- `--dry-run`
- `--log-level`

For ordinary training, `--validate-only` checks config and registered class
metadata without constructing a dataset or training components. Inspect the
dotted instance paths and deferred checks. Custom routing, actual files and
loader-dependent values need further checks. Reinforcement learning retains
its separate setup check.

`--name` overrides `runtime.name` and the fallback config filename stem.
Quote expressions in the shell, for example
`--name 'baseline_${seed}'`. The name must resolve before dispatch.

## `dl-smoke`

Run real step methods in a disposable CPU setup. A training step can
backpropagate and update the temporary model. The check uses temporary
output, disables configured callbacks and tracking, and reports observed
and unobserved components. It cannot verify branches that did not run.

```bash
uv run dl-smoke --config experiments/debug.yaml --synthetic
uv run dl-smoke --config experiments/debug.yaml
uv run dl-smoke --config experiments/debug.yaml --split validation
```

For a training configuration, `--synthetic` uses four samples per phase
by default and exercises training, validation and test. The real-data
default is one training batch. Use `--split train`, `--split validation`
or `--split test` to select one phase. Synthetic mode reads class-level
[contracts](1_configuration.md#data-and-computation-contracts). It cannot
establish the real loader length or exercise custom collation.

## `dl-inspect-dataset`

Prints split sizes and one collated batch preview for the configured dataset.

```bash
uv run dl-inspect-dataset --config experiments/debug.yaml --synthetic
uv run dl-inspect-dataset --config experiments/debug.yaml --sample-split train
```

Useful flags:

- `--config`
- `--sample-split`
- `--synthetic` for a generated preview with unknown real split sizes

Notes:

- preserves the configured split logic so the reported split sizes match the
  real dataset behavior
- forces single-process loading so inspection stays lightweight

## `dl-sweep`

Generates run configs from a sweep spec and dispatches them through the
configured executor.

```bash
uv run dl-sweep experiments/lr_sweep.yaml
uv run dl-sweep experiments/lr_sweep.yaml --only "lr_0.001_seed_2025" --preview
```

Useful flags:

- `--preview`
- `--export`
- `--only`
- `--skip`
- `--dry-run`
- `--resume`
- `--resume-failed` (local)
- `--resume-stopped` (local)
- `--resume-all` (local)
- `--overwrite`
- `--max-workers`
- `--compute`
- `--environment`

Notes:

- `--preview` prints the expanded sweep matrix and exits before saving configs
  or starting runs
- `--export preview.csv` or `--export preview.json` writes that matrix to disk
- `--only` and `--skip` accept repeatable run-name glob patterns; selected runs
  keep their original sweep indices for tracking. `--resume` only retries that
  original selection, even when the filters are omitted. Final run names must
  be unique; templates may choose which grid fields define a run name
- a fresh execution asks before replacing an existing sweep tracker and its
  generated configs; use `--overwrite` to allow this in non-interactive runs
- `--compute` and `--environment` override the matching `executor` config fields
- `--max-workers` overrides `executor.max_workers`; when neither is set the
  runner uses one worker
- a sweep must use one executor name across its expanded grid; mixed names are
  rejected before resume filtering unless `--executor local` selects local
  execution for the whole command
- `--dry-run` still writes generated run YAML and goes through normal executor
  wiring, but does not execute the runs or replace the tracker
- for local sweeps, `--resume` selects pending runs, `--resume-failed` selects
  failed runs, `--resume-stopped` selects stopped runs, and `--resume-all` selects
  all three statuses. The modes are mutually exclusive and reject `--overwrite`
- local exit codes depend on runs claimed by this invocation: 0 for completion
  or an empty selection, 1 for a failure, 3 for an unconfirmed result, and 130
  for stop-all. Excluded historical failures or unknown rows remain visible in
  the sweep history without determining this command's exit code
- other executors retain failed-and-pending `--resume` and their existing exit
  rules; the three additional resume flags require a local executor
- running and unknown jobs remain ineligible for automatic retries and need
  reconciliation with their execution backend
- resume uses the saved launch inputs and original selection for new sweeps.
  Keep the `launch/` directory beside `sweep_tracking.json`. Changing a base
  config or preset cannot update the saved run inputs. Start a fresh sweep to
  apply changed inputs

In an interactive sweep using standard local subprocess execution, Ctrl-C opens
a numbered menu of owned active runs.
Enter `2,3` to stop those displayed rows, Enter to continue, or `all` to stop the
whole command. A second Ctrl-C also stops all owned runs, including during
selective shutdown. Enter resets the sequence so a later Ctrl-C opens a new menu.
Invalid input performs no stops, and the menu's row numbers remain fixed if runs
finish while you choose. Already completed results are preserved.

New launches pause while the menu is open; existing jobs keep running. Confirmed
user stops persist as `stopped`, separately from `failed`. Unstarted jobs stay
pending after stop-all. Without a terminal, Ctrl-C stops everything directly;
EOF at the menu also stops everything. `dl-run` retains direct first-Ctrl-C cleanup
for its single local run and exits with code 130.

Custom `LocalExecutor.execute_run()` overrides keep their execution hook in both
sequential and parallel sweeps through the shared executor dispatch. That path
does not provide the selective menu. Override `build_command()` to customize
commands while keeping supervision and selective stopping.

## `dl-sync`

Synchronizes tracked run artifacts into the local repository when the active
backend supports artifact download.

```bash
uv run dl-sync --sweep experiments/lr_sweep.yaml --artifacts
```

Useful flags:

- `--sweep`
- `--artifacts`
- `--force`

Notes:

- local-backed sweeps simply refresh tracker paths from the local artifact tree
- remote-backed integrations can download artifact bundles and patch
  `sweep_tracking.json` with the resolved local paths

## `dl-analyze`

Reads local or backend-provided sweep tracking and writes a compact analysis
report.

```bash
uv run dl-analyze --sweep experiments/lr_sweep.yaml
uv run dl-analyze --sweep experiments/lr_sweep.yaml --name pareto_f1
uv run dl-analyze --sweep experiments/lr_sweep.yaml --compare latest
uv run dl-analyze --sweep experiments/lr_sweep.yaml --metric test/f1 --mode max
uv run dl-analyze --sweep experiments/lr_sweep.yaml \
  --metric test/f1 --mode max \
  --metric test/accuracy --mode max \
  --rank-method rank-sum
```

Useful flags:

- `--json`
- `--force`
- `--name`
- `--compare`
- `--metric`
- `--mode`
- `--rank-method`

Notes:

- ranking defaults to `test/accuracy` with `max`
- `--metric` and `--mode` are repeatable and matched by order
- fetched remote metric histories are cached in `analysis_cache.json`
- reports are written under `analysis/v1.md`, `analysis/v2.md`, and so on
- a matching JSON report is always written next to each Markdown report
- `--compare latest` or `--compare v1` compares the current analysis against a
  saved JSON report
- supported rank methods are `lexicographic`, `rank-sum`, and `pareto`

## `dl-train-worker`

Internal worker entrypoint used by executors. This is the direct trainer
process, not the normal user-facing entrypoint.

```bash
uv run dl-train-worker --config configs/base.yaml
```

In normal usage, prefer `dl-run` or `dl-sweep`.
