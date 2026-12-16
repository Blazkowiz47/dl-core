# Technical: 4. Local Component Loading

`dl-core` supports two kinds of component loading.

## Built-In Components

`load_builtin_components()` imports the package modules that own built-in
registrations:

- accelerators
- augmentations
- callbacks
- criterions
- datasets
- executors
- metric managers
- metric states
- metrics
- optimizers
- schedulers
- trainers

Installed runtime extensions are loaded after the built-ins. A broken optional
extension emits a warning and its partial registrations are removed, so it does
not block unrelated components. A config that selects a component from that
extension still fails when the missing component is resolved.

## Local Experiment Components

`load_local_components()` looks for the nearest parent directory that contains:

- `pyproject.toml`
- `src/`

If it finds that project root, it:

1. adds `src/` to `sys.path`
2. imports `bootstrap.py` when present
3. imports each known component package in `src/`

That is why local wrappers in `src/datasets/`, `src/models/`, `src/trainers/`,
and other component folders register automatically when you run `dl-run` or
`dl-sweep` from inside the experiment repository.

## Types and instances

A decorator such as `@register_model("resnet_example")` registers an
implementation. The registry holds that type once. A config can construct
separate instances from the same registration.

```yaml
models:
  teacher: {type: resnet_example, num_classes: 2}
  student: {type: resnet_example, num_classes: 2}
```

Access them as `self.models["teacher"]` and `self.models["student"]`.
Implement the routing in the project trainer and select trainable owners
explicitly in the optimizer. A name alone does not freeze a teacher.

Import each decorated class in its component package's `__init__.py`.
For example, import project metric states in `src/metric_states/__init__.py`.
Keep file scanning, model construction and connections out of module
initialization. Static checks and synthetic smoke also import these packages.

## Practical Implication

The scaffolded `src/` tree is the registration boundary. Keep project-specific
components there, not inside `dl-core`.
