"""Immutable local recovery generations coordinated on the training thread."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from dl_core.diagnostics.distributed import collective_site

logger = logging.getLogger(__name__)
_VERSION = 1


@dataclass(frozen=True)
class Generation:
    """Agreed capture identity, including the pointer observed before staging."""

    id: str
    run_id: str
    attempt_id: str
    config_fingerprint: str
    world_size: int
    iteration: int
    requested_iteration: int
    requested_at: float
    captured_at: float
    parent: str | None
    format_version: int = _VERSION


def _digest(path: Path) -> dict[str, Any]:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Unexpected recovery symlink at {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
        return {"size": stream.tell(), "sha256": digest.hexdigest()}


def verify_file(path: Path, metadata: dict[str, Any]) -> None:
    """Verify a payload's size and SHA-256 against the manifest."""
    if _digest(path) != metadata:
        raise ValueError(f"Recovery size or checksum mismatch for {path}")


def _replace_json(path: Path, payload: dict[str, Any]) -> None:
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _references(directory: Path) -> list[dict[str, str]]:
    """Only a successfully replaced pointer makes a manifest recoverable."""
    errors = []
    for name in ("latest.json", "previous.json"):
        try:
            pointer = json.loads((directory / name).read_bytes())
            refs = pointer["generations"]
            if pointer["format_version"] != _VERSION or not isinstance(refs, list) or not refs:
                raise ValueError("Invalid recovery pointer")
            for ref in refs:
                if not re.fullmatch("[a-f0-9]{32}", ref["id"]) or not re.fullmatch(
                    "[a-f0-9]{64}", ref["sha256"]
                ):
                    raise ValueError("Invalid recovery reference")
            if len({ref["id"] for ref in refs}) != len(refs):
                raise ValueError("Duplicate recovery ID in pointer")
            return refs
        except FileNotFoundError:
            continue
        except (ValueError, KeyError, TypeError) as error:
            errors.append(f"{name}: {error}")
    if errors:
        raise ValueError(f"Unreadable recovery pointers: {errors}")
    return []


def read_manifest(directory: Path, reference: dict[str, str]) -> dict[str, Any]:
    """Validate manifest identity, progress and exact expected file names."""
    if not re.fullmatch("[a-f0-9]{32}", reference["id"]):
        raise ValueError("Invalid recovery ID")
    path = directory / f"recovery_{reference['id']}" / "manifest.json"
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Unexpected recovery symlink at {path}")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != reference["sha256"]:
        raise ValueError(f"Manifest checksum mismatch for {path}")
    manifest = json.loads(content)
    if manifest["format_version"] != _VERSION or manifest["id"] != reference["id"]:
        raise ValueError("Invalid recovery format or ID")
    if not all(isinstance(manifest[key], str) and manifest[key] for key in (
        "run_id", "attempt_id", "config_fingerprint"
    )):
        raise ValueError("Invalid recovery identity")
    counters = [manifest[key] for key in ("requested_iteration", "iteration", "committed_iteration")]
    if any(type(value) is not int or value < 0 for value in counters) or counters != sorted(counters):
        raise ValueError("Invalid recovery counters")
    size = manifest["world_size"]
    files = manifest["files"]
    if type(size) is not int or size < 1 or not isinstance(files, dict) or len(files) != size + 1:
        raise ValueError("Invalid recovery topology or file count")
    if "shared.pth" not in files or any(f"ranks/rank_{rank}.pth" not in files for rank in range(size)):
        raise ValueError("Missing recovery state")
    return manifest


def committed_files(manifest: Path) -> tuple[Path, ...]:
    """Return verified payload paths followed by their committed manifest."""
    directory = manifest.parent.parent
    for ref in _references(directory):
        if manifest == directory / f"recovery_{ref['id']}" / "manifest.json":
            files = read_manifest(directory, ref)["files"]
            paths = []
            for name, metadata in files.items():
                path = manifest.parent / name
                verify_file(path, metadata)
                paths.append(path)
            return (*paths, manifest)
    raise ValueError(f"Uncommitted recovery manifest: {manifest}")


class RecoveryStore:
    """Publish to a shared local filesystem with atomic same-directory replace."""

    def __init__(
        self,
        directory: str | Path,
        *,
        run_id: str,
        attempt_id: str,
        config_fingerprint: str,
        world_size: int = 1,
        rank: int = 0,
        retain: int = 2,
    ) -> None:
        if not 0 <= rank < world_size or retain < 2:
            raise ValueError("Invalid rank, world size or recovery retention (minimum 2)")
        if not all(isinstance(value, str) and value for value in (run_id, attempt_id, config_fingerprint)):
            raise ValueError("Recovery requires run, attempt and configuration identities")
        self.directory = Path(directory)
        self.world_size = world_size
        self.rank = rank
        self.retain = retain
        self.identity = dict(run_id=run_id, world_size=world_size, config_fingerprint=config_fingerprint)
        self.attempt_id = attempt_id

    def gather(self, value: Any) -> list[Any]:
        """Exchange control metadata on the training thread only."""
        if self.world_size == 1:
            return [value]
        if not dist.is_initialized() or dist.get_world_size() != self.world_size or dist.get_rank() != self.rank:
            raise RuntimeError("Recovery topology disagrees with the distributed process group")
        values = [None] * self.world_size
        dist.all_gather_object(values, value)
        return values

    def record_capability(self, capability: dict[str, Any]) -> None:
        """Keep the latest prepared loader report beside this run's checkpoints."""
        self.directory.mkdir(parents=True, exist_ok=True)
        _replace_json(self.directory / f"recovery_capability_rank_{self.rank}.json", {
            **self.identity, "attempt_id": self.attempt_id, "rank": self.rank, **capability,
        })

    def _parent(self) -> str | None:
        try:
            return _digest(self.directory / "latest.json")["sha256"]
        except FileNotFoundError:
            return None

    def begin(
        self,
        iteration: int,
        *,
        requested_iteration: int | None = None,
        requested_at: float | None = None,
    ) -> Generation:
        """Agree on capture progress, participants and a fresh generation ID."""
        request = dict(
            **self.identity, attempt_id=self.attempt_id, iteration=iteration,
            requested_iteration=iteration if requested_iteration is None else requested_iteration,
        )
        generation = error = None
        if self.rank == 0:
            try:
                requested = request["requested_iteration"]
                if type(requested) is not int or type(iteration) is not int or not 0 <= requested <= iteration:
                    raise ValueError("Invalid recovery counters")
                now = time.time()
                generation = Generation(
                    **request, id=uuid.uuid4().hex, parent=self._parent(),
                    captured_at=now, requested_at=now if requested_at is None else requested_at,
                )
            except Exception as exc:
                error = str(exc)
        with collective_site("recovery/begin"):
            reports = self.gather((self.rank, request, generation, error))
        if len(reports) != self.world_size or any(
            report[:2] != (rank, request) for rank, report in enumerate(reports)
        ):
            raise RuntimeError("Recovery request disagrees across ranks")
        generation, error = reports[0][2:]
        if generation is None:
            raise RuntimeError(f"Cannot begin recovery: {error}")
        return generation

    def write(
        self, generation: Generation, shared: dict[str, Any], local: dict[str, Any]
    ) -> dict[str, Any]:
        """Persist one immutable snapshot without any distributed operations."""
        if not re.fullmatch("[a-f0-9]{32}", generation.id) or (
            generation.attempt_id != self.attempt_id
            or any(getattr(generation, key) != value for key, value in self.identity.items())
        ):
            raise ValueError("Invalid recovery generation identity")
        folder = self.directory / f"recovery_{generation.id}"
        (folder / "ranks").mkdir(parents=True, exist_ok=True)
        states = {f"ranks/rank_{self.rank}.pth": local}
        if self.rank == 0:
            states["shared.pth"] = shared
        files = {}
        for name, state in states.items():
            path = folder / name
            with path.open("xb") as stream:
                torch.save({"generation": asdict(generation), "name": name, "state": state}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            # Validate the restricted decoder without duplicating tensor storage.
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if payload["generation"] != asdict(generation) or payload["name"] != name:
                raise ValueError(f"Stale recovery payload: {name}")
            files[name] = _digest(path)
        return {
            "generation": asdict(generation), "rank": self.rank, "files": files,
            "capability": local.get("capability"),
        }

    def commit(
        self,
        generation: Generation,
        receipt: dict[str, Any] | None,
        *,
        error: Exception | str | None = None,
        committed_iteration: int | None = None,
    ) -> Path:
        """Collect writer outcomes and report the same publication result on every rank."""
        counter = generation.iteration if committed_iteration is None else committed_iteration
        with collective_site("recovery/receipts"):
            reports = self.gather((generation, counter, receipt, None if error is None else str(error)))
        failure = None
        if self.rank == 0:
            try:
                if len(reports) != self.world_size:
                    raise ValueError("Missing recovery participants")
                if generation.attempt_id != self.attempt_id or any(
                    getattr(generation, key) != value for key, value in self.identity.items()
                ):
                    raise ValueError("Incompatible recovery generation identity")
                if type(counter) is not int or counter < generation.iteration:
                    raise ValueError("Invalid recovery commit counter")
                files = {}
                for rank, (capture, position, result, reason) in enumerate(reports):
                    if reason is not None or result is None:
                        raise ValueError(f"rank {rank} writer failed: {reason}")
                    if (capture, position) != (generation, counter) or (
                        result["generation"], result["rank"]
                    ) != (asdict(generation), rank):
                        raise ValueError(f"Stale recovery receipt from rank {rank}")
                    expected = {f"ranks/rank_{rank}.pth"}
                    if rank == 0:
                        expected.add("shared.pth")
                    if set(result["files"]) != expected:
                        raise ValueError(f"Incomplete recovery receipt from rank {rank}")
                    files.update(result["files"])
                capabilities = [row[2].get("capability") for row in reports]
                self._publish(generation, counter, files, capabilities)
            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"
        with collective_site("recovery/commit"):
            failure = self.gather(failure)[0]
        if failure is not None:
            raise RuntimeError(f"Recovery publication failed: {failure}")
        return self.directory / f"recovery_{generation.id}" / "manifest.json"

    def _publish(
        self, generation: Generation, counter: int, files: dict[str, Any],
        capabilities: list[dict[str, Any] | None],
    ) -> None:
        folder = self.directory / f"recovery_{generation.id}"
        for name, metadata in files.items():
            verify_file(folder / name, metadata)
        with (self.directory / ".recovery.lock").open("a+b") as lock:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self._parent() != generation.parent:
                raise ValueError("Stale recovery generation")
            old = _references(self.directory)
            retained = []
            for ref in old:
                prior = self.directory / f"recovery_{ref['id']}"
                try:
                    manifest = read_manifest(self.directory, ref)
                    for name, metadata in manifest["files"].items():
                        verify_file(prior / name, metadata)
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    logger.warning("Skipping damaged generation %s: %s", prior, exc)
                    continue
                if any(manifest[key] != value for key, value in self.identity.items()):
                    raise ValueError("Incompatible recovery history")
                if manifest["iteration"] > generation.iteration:
                    raise ValueError("Stale recovery iteration")
                retained.append(ref)
                if len(retained) == self.retain - 1:
                    break
            path = folder / "manifest.json"
            payload = dict(
                **asdict(generation), committed_at=time.time(), committed_iteration=counter, files=files
            )
            if all(capabilities):
                payload["capability"] = {
                    "strict": all(report["strict"] for report in capabilities if report),
                    "ranks": capabilities,
                }
            _replace_json(path, payload)
            ref = {"id": generation.id, "sha256": _digest(path)["sha256"]}
            if read_manifest(self.directory, ref) != payload:
                raise ValueError("Manifest changed before publication")
            if retained:
                _replace_json(self.directory / "previous.json", {
                    "format_version": _VERSION, "generations": retained,
                })
            _replace_json(self.directory / "latest.json", {
                "format_version": _VERSION, "generations": [ref, *retained],
            })
            for expired in old:
                if expired not in retained:
                    shutil.rmtree(self.directory / f"recovery_{expired['id']}", ignore_errors=True)

    def save(self, iteration: int, shared: dict[str, Any], local: dict[str, Any]) -> Path:
        """Capture and synchronously publish on all ranks."""
        generation = self.begin(iteration)
        try:
            receipt = self.write(generation, shared, local)
        except Exception as exc:
            return self.commit(generation, None, error=exc)
        return self.commit(generation, receipt)

    def load_latest(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
        """Load the newest valid commit, returning None only for an empty store."""
        return self._load(self.directory / "latest.json")

    def load(self, path: str | Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Load an explicit committed manifest or latest.json pointer."""
        result = self._load(Path(path))
        if result is None:
            raise FileNotFoundError(f"No recovery at {path}")
        return result

    def _load(self, path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
        directory = path.parent if path.name == "latest.json" else path.parent.parent
        refs = []
        error = None
        try:
            refs = _references(directory)
            if path.name != "latest.json":
                refs = [ref for ref in refs if path == directory / f"recovery_{ref['id']}" / "manifest.json"]
                if not refs:
                    raise ValueError(f"Uncommitted recovery manifest: {path}")
        except Exception as exc:
            error = str(exc)
        with collective_site("recovery/pointers"):
            reports = self.gather((self.identity, refs, error))
        if len(reports) != self.world_size or any(
            report != (self.identity, refs, None) for report in reports
        ):
            raise RuntimeError(f"Recovery pointers or participants disagree: {reports}")
        if not refs:
            return None

        for ref in refs:
            folder = directory / f"recovery_{ref['id']}"
            states = []
            error = None
            incompatible = False
            try:
                manifest = read_manifest(directory, ref)
                for key, value in self.identity.items():
                    if manifest[key] != value:
                        incompatible = True
                        raise ValueError(f"Incompatible recovery {key}")
                expected = {key: manifest[key] for key in Generation.__dataclass_fields__}
                for name in ("shared.pth", f"ranks/rank_{self.rank}.pth"):
                    verify_file(folder / name, manifest["files"][name])
                    payload = torch.load(folder / name, weights_only=True, map_location="cpu")
                    if payload["generation"] != expected or payload["name"] != name:
                        raise ValueError(f"Stale recovery payload: {name}")
                    states.append(payload["state"])
            except Exception as exc:
                error = str(exc)
            with collective_site(f"recovery/load/{ref['id']}"):
                outcomes = self.gather((incompatible, error))
            if len(outcomes) != self.world_size or any(fatal for fatal, _ in outcomes):
                raise RuntimeError(f"Strict recovery rejected: {outcomes}")
            if all(reason is None for _, reason in outcomes):
                return states[0], states[1], manifest
            logger.warning("Skipping damaged generation %s: %s", folder, outcomes)
        raise RuntimeError(f"No valid committed recovery at {path}: {outcomes}")
