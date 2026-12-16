"""Inspect dataset split sizes and one example batch from a config."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from dl_core import load_builtin_components, load_local_components
from dl_core.core import DATASET_REGISTRY
from dl_core.core.base_dataset import BaseWrapper
from dl_core.synthetic import SyntheticDataset
from dl_core.utils.config import load_composed, resolve_config

_SPLITS = ("train", "validation", "test")
_LOCAL_RUNTIME = {"world_size": 1, "device_type": "cpu", "distributed_mode": "none"}


def _inspection_dataset(config: dict[str, Any], synthetic: bool) -> BaseWrapper | SyntheticDataset:
    """Select one data source, keeping real loaders in the current process."""
    options = config.get("dataset")
    if not isinstance(options, dict) or not options.get("name"):
        raise ValueError("dataset.name is required")
    options.setdefault("deterministic", config.get("deterministic", True))
    options.setdefault("seed", config.get("seed", 42))
    if synthetic:
        return SyntheticDataset(options)
    options["num_workers"] = {split: 0 for split in _SPLITS}
    options["prefetch_factor"] = {split: None for split in _SPLITS}
    options["persistent_workers"] = {split: False for split in _SPLITS}
    dataset = DATASET_REGISTRY.get(options["name"], options)
    if getattr(dataset, "auto_split", False):
        dataset.auto_generate_partitions()
    return dataset


def _format_value(value: Any) -> str:
    """Format a batch value for readable inspection output."""
    if isinstance(value, torch.Tensor):
        return f"tensor(shape={list(value.shape)}, dtype={value.dtype})"
    if isinstance(value, dict):
        return f"dict(keys={sorted(value.keys())})"
    if isinstance(value, list):
        return f"list(len={len(value)})"
    return repr(value)


def _print_mapping(title: str, values: dict[str, Any]) -> None:
    """Print a flat mapping with formatted values."""
    print(title)
    for key, value in values.items():
        print(f"  - {key}: {_format_value(value)}")


def _build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for dataset inspection."""
    parser = argparse.ArgumentParser(
        prog="dl-inspect-dataset",
        description="Inspect dataset split sizes and one collated batch.",
    )
    parser.add_argument(
        "--config",
        default="configs/base.yaml",
        help="Path to the experiment config file.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Preview four generated samples without opening the dataset.",
    )
    parser.add_argument(
        "--sample-split",
        default="train",
        choices=list(_SPLITS),
        help="Split to preview after computing split sizes.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run dataset inspection for one config."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        parser.error(f"Config file not found: {config_path}")

    load_builtin_components()
    load_local_components(config_path)
    try:
        config = resolve_config(load_composed(config_path), runtime=_LOCAL_RUNTIME)
        dataset = _inspection_dataset(config, args.synthetic)
    except (ValueError, NotImplementedError) as exc:
        parser.error(str(exc))

    print(f"Config: {config_path}")
    print(f"Dataset: {config['dataset']['name']}")
    if getattr(dataset, "classes", None):
        print(f"Classes: {list(dataset.classes)}")

    if args.synthetic:
        print("Source: synthetic (real split sizes unknown)")
        try:
            batch = dataset.batch(args.sample_split)
        except ValueError as exc:
            parser.error(str(exc))
        _print_mapping(f"{args.sample_split} batch", batch)
        return 0

    print("Split sizes")
    preview_loader = None
    for split in _SPLITS:
        dataloader = dataset.get_split(split)
        if dataloader is None:
            print(f"  - {split}: unavailable")
            continue

        try:
            split_size = len(dataloader.dataset)
        except TypeError:
            print(f"  - {split}: unknown size")
        else:
            print(f"  - {split}: {split_size} samples")
        if split == args.sample_split:
            preview_loader = dataloader

    batch = next(iter(preview_loader), None) if preview_loader is not None else None
    if batch is None:
        print(f"No preview batch available for split: {args.sample_split}")
        return 0

    _print_mapping(f"{args.sample_split} batch", batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
