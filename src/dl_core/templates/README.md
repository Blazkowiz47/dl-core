# dl-core Templates

These files back the `dl-init` command.

They are intentionally generic:

- project trainer with explicit train, validation, test and forward steps
- project dataset with synthetic sample contracts and a real-data skeleton
- project-owned ResNet baseline and registered classification criterion
- inherited debug config and a learning-rate sweep over a named optimizer
- generic accuracy and F1 metrics
- local executor defaults
- root-level reproducibility defaults in `base.yaml` via `seed` and `deterministic`

Azure-specific execution should be layered on top through `dl-azure`.
