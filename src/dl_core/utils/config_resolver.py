"""Typed configuration expressions, staged runtime dependencies and provenance."""

from __future__ import annotations

import copy
import math
import operator
import re
from typing import Any, Callable

import yaml


class ConfigResolutionError(ValueError):
    """An invalid config dependency with its originating declaration."""

    status = "INVALID"

    def __init__(self, path: str, source: str, reason: str) -> None:
        self.path = path
        self.source = source
        super().__init__(f"{path} ({source}): {reason}")


class Config(dict):
    """A run mapping with out-of-band metadata, invisible to YAML consumers."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.sources: dict[str, dict] = {}
        self.deferred: dict[str, list[str]] = {}
        self.runtime_values: dict[str, Any] = {}

    def mark_source(self, path: str, source: str) -> None:
        """Record the declaration replacing a path and its descendants."""
        if path in self.sources:
            for child in list(self.sources):
                if child.startswith(f"{path}."):
                    del self.sources[child]
        self.sources[path] = {"source": source}


yaml.SafeDumper.add_representer(Config, yaml.SafeDumper.represent_dict)
yaml.Dumper.add_representer(Config, yaml.Dumper.represent_dict)

_SECRET = re.compile(
    r"(?:^|[._-])(?:password|passwd|pwd|secret|secret[_-]?key|api[_-]?key|access[_-]?key|"
    r"private[_-]?key|credentials?|connection[_-]?string|"
    r"(?:access|api|auth|bearer|sas|refresh)[_-]?token)(?:$|\.)|"
    r"(?:^|\.)(?:tracking|executor|auth|wandb|mlflow)(?:\.\w+)*\.token$",
    re.IGNORECASE,
)


def _sensitive_paths(config: dict, sources: dict) -> set[str]:
    """Follow credential inputs backwards, then protect aliases and consumers."""
    fields: dict[str, str] = {}
    protected = {path for path, entry in sources.items() if entry.get("sensitive")}
    upstream: list[str] = []
    consumers: dict[str, set[str]] = {}

    def visit(value: Any, path: str) -> None:
        if _SECRET.search(path):
            upstream.append(path)
        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, f"{path}.{key}" if path else str(key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f"{path}.{index}")
        elif isinstance(value, str) and value:
            fields[path] = value

    visit(config, "")
    seen = set()
    while upstream:
        path = upstream.pop()
        if path not in seen:
            seen.add(path)
            upstream.extend(sources.get(path, {}).get("dependencies", []))
    protected.update(seen)
    if protected:
        # YAML anchors and direct copies need not have expression dependencies.
        literals = {fields[path] for path in seen if path in fields}
        protected.update(path for path, value in fields.items() if value in literals)
        for path, entry in sources.items():
            for dependency in entry.get("dependencies", []):
                consumers.setdefault(dependency, set()).add(path)
        queue = list(protected)
        while queue:
            target = queue.pop()
            for path in consumers.get(target, ()):
                if path not in protected:
                    protected.add(path)
                    queue.append(path)
    return protected


def ensure_launchable(config: dict) -> None:
    """Reject literal credentials or already redacted inputs at actual dispatch."""
    snapshot_config(config, reject_secrets=True)


def snapshot_config(
    config: dict, *, reject_secrets: bool = False, sources: dict | None = None
) -> dict:
    """Copy publishable settings, including deferred expressions, without secrets."""
    if sources is None:
        sources = getattr(config, "sources", {})
    protected = _sensitive_paths(config, sources)

    def snapshot(value: Any, path: str) -> Any:
        if value is None:
            return None
        if (
            path in protected
            or isinstance(value, str) and value == "[REDACTED]"
        ):
            if reject_secrets:
                raise ValueError(f"{path}: supply credentials outside the launch config")
            return "[REDACTED]"
        if isinstance(value, dict):
            return {
                k: snapshot(v, f"{path}.{k}" if path else str(k))
                for k, v in value.items() if k != "_config_path"
            }
        if isinstance(value, list):
            return [snapshot(v, f"{path}.{i}") for i, v in enumerate(value)]
        return copy.deepcopy(value)

    return snapshot(config, "")


# Stages are ordered by producer availability. Rank-local values are never shared.
_ACCELERATOR = {"world_size", "device_type", "distributed_mode"}
_DATA = {"steps_per_epoch", "train_dataset_size", "batch_size_per_device"}
_PLAN = {"global_batch_size", "effective_batch_size", "total_iterations",
         "total_optimizer_steps", "optimizer_steps"}
_STATIC_SECTIONS = {
    "accelerator", "executor", "seed", "deterministic", "auto_resume_local",
    "runtime", "tracking", "experiment",
}
_COMPONENTS = {"models", "optimizers", "criterions", "schedulers", "trainer",
               "metric_managers", "callbacks", "augmentations"}
_BUDGET = {"iterations", "epochs", "optimizer_steps", "budget"}
_PENDING = object()
_MISSING = object()
_REFERENCE = re.compile(r"\$\{([^{}]+)\}")
_REMOTE_REFERENCE = re.compile(r"\$\{\{\s*[\w.-]+\s*\}\}")
_NUMBER = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_PATH = re.compile(r"[a-zA-Z_][\w-]*(?:\.[\w-]+|\[\d+\])*")
_OPERATORS = {
    "+": operator.add, "-": operator.sub, "*": operator.mul,
    "/": operator.truediv, "//": operator.floordiv, "%": operator.mod,
}


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite number")
    if isinstance(value, int) and value.bit_length() > 4096:
        raise ValueError("integer too large")
    return value


def _calculate(name: str, args: list) -> Any:
    if name == "len" and len(args) == 1:
        if args[0] is _PENDING:
            return _PENDING
        if not isinstance(args[0], (str, list, dict)):
            raise ValueError("len requires a list, mapping or string")
        return len(args[0])
    for arg in args:
        if arg is not _PENDING and type(arg) not in (int, float):
            raise ValueError(f"{name} requires numeric operands")
    if name in ("/", "//", "%", "ceil_div", "exact_div") and args[1] == 0:
        raise ValueError("division by zero")
    if name in _OPERATORS:
        function = _OPERATORS[name]
    elif name in ("ceil", "floor") and len(args) == 1:
        function = math.ceil if name == "ceil" else math.floor
    elif name in ("min", "max") and args:
        function = min if name == "min" else max
    elif name == "round" and len(args) in (1, 2):
        if len(args) == 2 and args[1] is not _PENDING and type(args[1]) is not int:
            raise ValueError("round precision must be an integer")
        function = round
    elif name in ("exact_div", "ceil_div") and len(args) == 2:
        if any(v is not _PENDING and type(v) is not int for v in args):
            raise ValueError(f"{name} requires integers")
        if _PENDING in args:
            return _PENDING
        quotient, remainder = divmod(*args)
        if name == "exact_div" and remainder:
            raise ValueError("exact_div requires an integral result")
        return quotient + int(bool(remainder))
    else:
        raise ValueError(f"unsupported function or argument count: {name}")
    if _PENDING in args:
        return _PENDING
    if name in ("min", "max"):
        return function(args)
    return _finite(function(*args))


def _evaluate(text: str, lookup: Callable, exists: Callable) -> Any:
    """Parse the small expression grammar directly, without Python evaluation."""
    pos = 0
    if len(text) > 4096:
        raise ValueError("expression too long")

    def take(token: str) -> bool:
        nonlocal pos
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if text.startswith(token, pos):
            pos += len(token)
            return True
        return False

    def expression(level: int = 0) -> Any:
        nonlocal pos
        if take("+"):
            value = _calculate("+", [0, expression(3)])
        elif take("-"):
            value = _calculate("-", [0, expression(3)])
        elif take("("):
            value = expression()
            if not take(")"):
                raise ValueError("missing closing parenthesis")
        elif number := _NUMBER.match(text, pos):
            pos = number.end()
            raw = number.group()
            value = _finite(int(raw) if raw.isdigit() else float(raw))
        elif field := _PATH.match(text, pos):
            pos = field.end()
            raw = field.group()
            if take("("):
                args = []
                if not take(")"):
                    args.append(expression())
                    while take(","):
                        args.append(expression())
                    if not take(")"):
                        raise ValueError("missing closing parenthesis")
                value = _calculate(raw, args)
            else:
                # A declared hyphenated key wins over an unspaced subtraction.
                path = re.sub(r"\[(\d+)\]", r".\1", raw)
                while "-" in path and not exists(path):
                    raw = raw.rsplit("-", 1)[0]
                    pos = field.start() + len(raw)
                    path = re.sub(r"\[(\d+)\]", r".\1", raw)
                value = lookup(path)
        else:
            raise ValueError("expected a number, path or allowed function")
        while True:
            if level < 2 and (take("//") or take("*") or take("/") or take("%")):
                op = "//" if text[pos - 2:pos] == "//" else text[pos - 1]
                value = _calculate(op, [value, expression(2)])
            elif level < 1 and (take("+") or take("-")):
                value = _calculate(text[pos - 1], [value, expression(1)])
            else:
                return value

    result = expression()
    if pos != len(text):
        raise ValueError("invalid expression syntax")
    return result


def resolve_value(config: dict, expression: Any) -> Any:
    """Resolve only the selected value and dependencies for a sweep predicate."""
    return _Resolver(config).resolve("<selection>", expression, final=True)


def resolve_config(config: dict, runtime: dict | None = None, *, final: bool = False) -> Config:
    """Resolve an independent run, requiring all dependencies at the final stage."""
    resolver = _Resolver(config, runtime)
    for key, value in resolver.raw.items():
        resolver.result[key] = resolver.resolve(str(key), value, final=final)
    # A reference may have asked for a default after we visited its component.
    for path in resolver.defaults:
        parts = path.split(".")
        parent = resolver.result
        for part in parts[:-1]:
            if parent[part] is None:
                parent[part] = {}
            parent = parent[part]
        parent[parts[-1]] = resolver.values[path]
    sources = resolver.result.sources
    if any(_SECRET.search(path) for path in sources):
        for path in _sensitive_paths(resolver.result, sources):
            if path not in sources:
                continue
            sources[path]["sensitive"] = True
            parts = path.split(".")
            selector = parts[-1] in {"type", "name"} and parts[0] in (
                _COMPONENTS | {"dataset", "executor", "accelerator"}
            )
            if selector or path.endswith(".continue_model") or path in {
                "runtime.name", "tracking.run_name", "runtime.output_dir", "experiment.name",
                "tracking.experiment_name", "runtime.log_level", "executor", "accelerator",
            }:
                raise ConfigResolutionError(path, sources[path]["source"], "cannot use secret values")
    dataset = resolver.result.get("dataset")
    if isinstance(dataset, dict) and not resolver.waiting.get("dataset.classes"):
        classes = dataset.get("classes")
        count = dataset.get("num_classes")
        if (
            isinstance(classes, list) and count is not None
            and not resolver.waiting.get("dataset.num_classes")
            and (type(count) is not int or count != len(classes))
        ):
            raise ConfigResolutionError(
                "dataset.num_classes", sources["dataset.num_classes"]["source"],
                f"Mismatch: dataset.num_classes conflicts with dataset.classes containing "
                f"{len(classes)} labels ({sources['dataset.classes']['source']})",
            )
    return resolver.result


class _Resolver:
    """Memoize path values and their producers for one resolution stage."""

    def __init__(self, config: dict, runtime: dict | None = None) -> None:
        self.raw = copy.deepcopy(dict(config))
        self.result = Config()
        self.result.runtime_values = copy.deepcopy(getattr(config, "runtime_values", {}))
        self.result.runtime_values.update(copy.deepcopy(runtime or {}))
        self.origins = getattr(config, "sources", {}).copy()
        for path, entry in self.origins.items():
            if entry["source"] == "runtime":
                self.result.sources[path] = copy.deepcopy(entry)
        self.values: dict[str, Any] = {}
        self.defaults: dict[str, Any] = {}
        self.waiting: dict[str, set[str]] = {}
        self.sensitive: set[str] = set()
        self.stack: list[str] = []

        # Defaults participate in the same dependency graph as written fields.
        dataset = self.raw.get("dataset")
        if not isinstance(dataset, dict):
            return
        if "classes" not in dataset and dataset.get("class_order") is not None:
            dataset["classes"] = "${dataset.class_order}"
            self.origins["dataset.classes"] = {"source": "dataset.class_order"}
        if dataset.get("classes") is not None and "num_classes" not in dataset:
            dataset["num_classes"] = "${len(dataset.classes)}"
            self.origins["dataset.num_classes"] = {"source": "dataset.classes"}
        if dataset.get("num_classes") is None:
            return
        kinds = {}
        for section in ("trainer", "models", "criterions", "metric_managers"):
            entries = self.raw.get(section)
            if isinstance(entries, dict):
                for name, spec in entries.items():
                    if isinstance(spec, dict) or spec is None:
                        options = spec or {}
                        field = "type" if "type" in options else "name"
                        kind = options.get(field, name)
                        if isinstance(kind, str) and "${" in kind:
                            kind = self.resolve(f"{section}.{name}.{field}", kind)
                        kinds.setdefault(section, {})[name] = kind
        targets = [
            ("metric_managers", name)
            for name, kind in kinds.get("metric_managers", {}).items() if kind in ("standard", "standard_act")
        ]
        models = kinds.get("models", {})
        if (
            list(kinds.get("trainer", {}).values()) == ["standard"]
            and list(kinds.get("criterions", {}).values()) in (["crossentropy"], ["bce_with_logits"])
            and len(models) == 1
        ):
            targets.append(("models", next(iter(models))))
        for section, name in targets:
            spec = self.raw[section][name] or {}
            if "num_classes" not in spec:
                path = f"{section}.{name}.num_classes"
                count = self._declared_default(path) if section == "models" else _MISSING
                if count is _MISSING:
                    count = "${dataset.num_classes}"
                    self.origins[path] = {"source": "dataset.num_classes"}
                self.raw[section][name] = {**spec, "num_classes": count}

    def _declared_default(self, path: str) -> Any:
        """Consult registered metadata without constructing a component."""
        from dl_core.core import registry

        parts = path.split(".")
        section = parts[0]
        entries = self.raw.get(section)
        if not isinstance(entries, dict):
            return _MISSING
        if len(parts) == 3 and section in _COMPONENTS and parts[1] in entries:
            spec = entries[parts[1]] or {}
            fallback = parts[1]
        elif len(parts) == 2 and section in {"dataset", "accelerator", "executor", "optimizers", "schedulers"}:
            spec = entries
            fallback = None
        else:
            return _MISSING
        if not isinstance(spec, dict) or parts[-1] in ("type", "name"):
            return _MISSING
        selector = "type" if "type" in spec else "name"
        kind = spec.get(selector, fallback)
        prefix = path.rpartition(".")[0]
        if isinstance(kind, str) and "${" in kind:
            kind = self.resolve(f"{prefix}.{selector}", kind)
        if not isinstance(kind, str):
            return _MISSING
        catalog = getattr(registry, f"{section.removesuffix('s').upper()}_REGISTRY")
        component = catalog.registered_items().get(kind)
        for field in reversed(getattr(component, "CONFIG_FIELDS", ())):
            if field["name"] == parts[-1] and "default" in field:
                self.origins[path] = {"source": f"{kind}.CONFIG_FIELDS.{parts[-1]}"}
                return copy.deepcopy(field["default"])
        return _MISSING

    def _read(self, path: str) -> Any:
        """Look through mappings, indices and references to collections."""
        parts = path.split(".")
        if parts[0] == "runtime" and len(parts) > 1:
            key = parts[1]
            if key in _ACCELERATOR | _DATA | _PLAN:
                if len(parts) > 2 and (key != "optimizer_steps" or len(parts) != 3):
                    raise KeyError(path)
                optimizers = self.raw.get("optimizers") or {}
                if key == "total_optimizer_steps" and len(optimizers) > 1 and "name" not in optimizers:
                    raise ValueError("runtime.total_optimizer_steps is ambiguous; use runtime.optimizer_steps.<name>")
                if key == "optimizer_steps" and len(parts) == 3:
                    if parts[2] not in optimizers and "name" not in optimizers:
                        raise KeyError(path)
                value = self.result.runtime_values.get(key)
                if len(parts) == 3 and value is not None:
                    value = value.get(parts[2])
                return _PENDING if value is None else value

        value = self.raw
        for i, key in enumerate(parts):
            if isinstance(value, str) and "${" in value:
                parent = ".".join(parts[:i])
                value = self.resolve(parent, value)
                if parent in self.sensitive:
                    self.sensitive.add(path)
                if self.waiting[parent]:
                    return _PENDING
            if isinstance(value, dict) and key in value:
                value = value[key]
            elif isinstance(value, list) and key.isdigit() and int(key) < len(value):
                value = value[int(key)]
            else:
                prefix = ".".join(parts[:i + 1])
                default = self._declared_default(prefix)
                if default is _MISSING:
                    raise KeyError(path)
                self.defaults[prefix] = default
                value = self.resolve(prefix, default)
        return value

    def _exists(self, path: str) -> bool:
        try:
            self._read(path)
            return True
        except KeyError:
            return False

    def resolve(self, path: str, raw: Any, *, final: bool = False) -> Any:
        """Resolve one node, propagating missing producers through references."""
        if path in self.stack:
            raise ValueError("Config dependency cycle: " + " -> ".join([*self.stack, path]))
        if path in self.values:
            return self.values[path]

        self.stack.append(path)
        pending: set[str] = set()
        self.waiting[path] = pending
        prior = self.origins.get(path, {})
        ancestor = path
        while ancestor and ancestor not in self.origins:
            ancestor = ancestor.rpartition(".")[0]
        source = self.origins.get(ancestor, {}).get("source", "config")
        dependencies = list(prior.get("dependencies", []))
        sensitive = bool(prior.get("sensitive"))
        result = self.result

        def lookup(target: str) -> Any:
            nonlocal sensitive
            if target not in dependencies:
                dependencies.append(target)
            try:
                value = self._read(target)
            except KeyError as exc:
                raise ValueError(f"{path}: unknown config path {target}") from exc
            if value is _PENDING:
                base = target.rpartition(".")[0]
                pending.update(self.waiting.get(base) or {target})
                result.sources[target] = {
                    "source": "runtime", "status": "DEFERRED", "dependencies": [],
                }
                return _PENDING
            if target.startswith("runtime.") and target.split(".")[1] in _ACCELERATOR | _DATA | _PLAN:
                self.origins[target] = {"source": "runtime"}
            value = self.resolve(target, value)
            pending.update(self.waiting[target])
            sensitive |= target in self.sensitive
            return _PENDING if self.waiting[target] else copy.deepcopy(value)

        def child(key: Any, item: Any) -> Any:
            subpath = f"{path}.{key}"
            resolved = self.resolve(subpath, item, final=final)
            if subpath in self.sensitive:
                self.sensitive.add(path)
            pending.update(self.waiting[subpath])
            return resolved

        try:
            if isinstance(raw, dict):
                value = {k: child(k, v) for k, v in raw.items()}
            elif isinstance(raw, list):
                value = [child(i, v) for i, v in enumerate(raw)]
            elif isinstance(raw, str) and "${" in raw:
                remainder = _REFERENCE.sub("", raw)
                if path.startswith("executor.command"):
                    remainder = _REMOTE_REFERENCE.sub("", remainder)
                if "${" in remainder:
                    raise ValueError(f"{path}: malformed reference")
                whole = _REFERENCE.fullmatch(raw)
                if whole:
                    value = _evaluate(whole[1], lookup, self._exists)
                else:
                    def substitute(match: re.Match) -> str:
                        scalar = _evaluate(match[1], lookup, self._exists)
                        if isinstance(scalar, (dict, list)):
                            raise ValueError(f"{path}: only scalar values can be interpolated")
                        return str(scalar)
                    value = _REFERENCE.sub(substitute, raw)
                if pending:
                    value = raw
                    result.deferred[path] = sorted(pending)
            else:
                value = _finite(raw)
            if (
                isinstance(value, float)
                and not value.is_integer()
                and path.rsplit(".", 1)[-1] in {
                    "batch_size", "height", "width", "num_classes", "num_workers",
                    "iterations", "epochs", "optimizer_steps", "gradient_accumulation_steps",
                }
            ):
                raise ValueError(f"{path} requires an integer")
        except ConfigResolutionError:
            raise
        except (ValueError, TypeError, ArithmeticError, RecursionError) as exc:
            raise ConfigResolutionError(path, source, str(exc)) from exc

        if sensitive or _SECRET.search(path):
            self.sensitive.add(path)
        if path in self.sensitive and path == "<selection>":
            raise ConfigResolutionError(path, source, "cannot use secret values")
        if pending and (path in result.deferred or final):
            parts = path.split(".")
            static = parts[0] in _STATIC_SECTIONS or (
                parts[0] in _COMPONENTS and (len(parts) <= 2 or parts[2] in {"type", "name"})
            ) or path in {"dataset.name", "dataset.type", "dataset"} or (
                parts[0] == "trainer" and parts[-1] == "continue_model"
            )
            required = {p.split(".")[1] for p in pending if p.startswith("runtime.")}
            data_cycle = (
                parts[0] == "dataset" or parts[0] == "trainer" and parts[-1] == "steps_per_epoch"
            ) and bool(required - _ACCELERATOR)
            plan_cycle = parts[0] == "trainer" and bool(set(parts[1:]) & _BUDGET) and bool(
                required & {"total_iterations", "optimizer_steps", "total_optimizer_steps"}
            )
            accumulation_cycle = (
                parts[0] == "optimizers" and parts[-1] == "gradient_accumulation_steps"
                and required & {"effective_batch_size", "optimizer_steps", "total_optimizer_steps"}
            )
            if final or static or data_cycle or plan_cycle or accumulation_cycle:
                reason = "unavailable" if final else "required before its producer"
                raise ConfigResolutionError(path, source, f"{', '.join(sorted(pending))} {reason}")

        result.sources[path] = {
            "source": source,
            "dependencies": dependencies,
            "status": "DEFERRED" if pending else "RESOLVED",
        }
        if sensitive:
            result.sources[path]["sensitive"] = True
        self.stack.pop()
        self.values[path] = value
        return value
