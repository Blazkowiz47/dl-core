"""Process-crash diagnostics for one run, attempt and global rank.

The caller supplies a fresh rank directory. The history is self-contained,
so a damaged critical definition does not invalidate archived events. A
shared file mapping gives process-level visibility, not node durability.
"""

from __future__ import annotations

from contextlib import ExitStack
import gzip
from heapq import merge
from itertools import chain
import json
import mmap
from pathlib import Path
from queue import Full, Queue
from struct import Struct
from threading import Lock, Thread
from time import monotonic_ns
from typing import Any, Iterable, Iterator, Literal
import zlib


_MAGIC = b"DLRING01"
_HEADER = Struct("<8sQ")
_PROGRESS = Struct("<QQ")  # latest issued sequence and its complement
_DROPS = Struct("<QQQQ")  # latest dropped range and complements
_WORD = Struct("<Q")
_MASK = (1 << 64) - 1
# Publication sequence, critical ordinal, timestamp, definition, counters, CRC.
_BODY = Struct("<QQQI4q")
_CRC = Struct("<I")
_SIZE = _BODY.size + _CRC.size
_BLOCK_MAGIC = b"DLHIST01"
_BLOCK = Struct("<8sII")
_CACHE_SIZE = 16_384
_SCALARS = {str, bool, int, type(None)}
_DEFINITION = json.JSONEncoder(separators=(",", ":"), sort_keys=True, allow_nan=False)


class Recorder:
    """Record JSON metadata with a bounded history queue and critical ring.

    Sizes count retained critical events, queued blocks and events per block,
    respectively. Adaptive overflow discards whole history blocks only.
    Always close on orderly exit to drain history and surface writer failures.
    """

    def __init__(
        self,
        directory: Path,
        *,
        ring_size: int = 16_384,
        queue_size: int = 8,
        block_size: int = 16_384,
        policy: Literal["adaptive", "blocking"] = "adaptive",
    ) -> None:
        if any(type(size) is not int or size < 1 for size in (ring_size, queue_size, block_size)):
            raise ValueError("Recorder sizes must be positive integers")
        if policy not in ("adaptive", "blocking"):
            raise ValueError("Recorder policy must be adaptive or blocking")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        for name in ("definitions.jsonl", "events.zlib", "events.json.gz"):
            if (self.directory / name).exists():
                raise FileExistsError(f"Existing diagnostic history in {self.directory}")
        self._capacity = ring_size
        self._block_size = block_size
        self._blocking = policy == "blocking"
        self._lock = Lock()
        self._seq = 0
        self.critical_count = 0
        self.dropped = 0
        self.queue_high_water = 0
        self.history_bytes = 0
        self._failure = False
        self._next_id = 1
        self._ids: dict[tuple[Any, ...] | bytes, tuple[int, bytes]] = {}
        self._published: set[int] = set()
        self._pending: list[bytes] = []
        self._templates: dict[int, bytes] = {}
        self._gap_start = 0
        self._queue: Queue[tuple[dict[int, bytes], list[bytes]] | None] = Queue(maxsize=queue_size)
        self._error: Exception | None = None
        # Header, first failure, retained entries, and one spare. Write all
        # pages before mapping to catch allocation failures at setup time.
        size = (ring_size + 3) * _SIZE
        with (self.directory / "flight_recorder.bin").open("x+b") as file:
            file.write(bytes(size))
            file.flush()
            self._ring = mmap.mmap(file.fileno(), size, access=mmap.ACCESS_WRITE)
        with ExitStack() as stack:
            stack.enter_context(self._ring)
            _HEADER.pack_into(self._ring, 0, _MAGIC, ring_size)
            _PROGRESS.pack_into(self._ring, _HEADER.size, 0, _MASK)
            for offset in range(0, size, mmap.PAGESIZE):
                self._ring[offset] = self._ring[offset]
            self._definitions = stack.enter_context(
                (self.directory / "definitions.jsonl").open("xb", buffering=0)
            )
            self._history = stack.enter_context(
                (self.directory / "events.zlib").open("xb", buffering=0)
            )
            self._thread = Thread(target=self._write, name="dl-core-diagnostics", daemon=True)
            self._thread.start()
            self._files = stack.pop_all()

    def record(self, event: dict[str, Any], critical: bool = False) -> int:
        """Snapshot an event and return its one-based sequence.

        The recorder owns seq and critical. time_ns defaults to monotonic
        time. Failures are always critical, even when the caller omits it.
        """
        with self._lock:
            if self._ring.closed:
                raise RuntimeError("Recorder is closed")
            kind = event.get("kind")
            if kind in ("gap", "corrupt"):
                raise ValueError(f"{kind} is reserved for decoder metadata")
            failure = kind in ("failure", "exception") or event.get("status") in (
                "failed",
                "error",
                "exception",
            )
            critical = critical or failure
            seq = self._seq + 1
            stamp = event["time_ns"] if "time_ns" in event else monotonic_ns()
            ordinal = self.critical_count + 1 if critical else 0
            body = self._encode(event, seq, stamp, ordinal)
            return self._append(seq, body, critical, failure)

    def _append(self, seq: int, body: bytes, critical: bool, failure: bool = False) -> int:
        self._seq = seq
        _PROGRESS.pack_into(self._ring, _HEADER.size, seq, seq ^ _MASK)
        if critical:
            # Publish the sequence last in the spare slot, preserving the last
            # capacity complete entries if the process dies during a write.
            slot = 2 + self.critical_count % (self._capacity + 1)
            if failure and not self._failure:
                self._publish(1, body)
                self._failure = True
            self._publish(slot, body)
            self.critical_count += 1
        self._pending.append(body)
        if len(self._pending) >= self._block_size:
            self._submit(block=self._blocking)
        return seq

    def compact(
        self, kind: str, fields: tuple, counters: tuple[int, int, int, int],
        stamp: int, critical: bool = False,
    ) -> int:
        """Pack a fixed schema. Only immutable metadata enters the definition cache."""
        template = (kind, fields)
        with self._lock:
            if self._ring.closed:
                raise RuntimeError("Recorder is closed")
            entry = self._ids.get(template)
            if entry is None:
                if kind == "scope":
                    status, rank, phase, stage, component, name, sized = fields
                    keys = ["iteration", "invocation"]
                    static = dict(kind=kind, status=status, rank=rank, phase=phase,
                                  stage=stage, component_type=component, component_name=name)
                    if sized:
                        keys.append("batch_size")
                    else:
                        static["batch_size"] = None
                    if status == "end":
                        keys.append("duration_ns")
                elif kind in ("collective", "collective_input"):
                    static = dict(fields)
                    keys = ["iteration", "invocation", "group_seq"]
                    if kind == "collective" and static["status"] != "enter":
                        keys.append("duration_ns")
                elif kind == "tensor_path":
                    rank, phase, route, edges, failed = fields
                    static = dict(kind=kind, rank=rank, phase=phase, route=route,
                                  edges=edges, failed=failed)
                    keys = ["iteration", "invocation", "evaluation", "step"]
                else:
                    raise ValueError(f"Unsupported compact event {kind}")
                entry = self._define(template, _DEFINITION.encode([keys, static]).encode())
            ordinal = self.critical_count + 1 if critical else 0
            seq = self._seq + 1
            body = self._pack(entry, seq, stamp, ordinal, counters)
            return self._append(seq, body, critical)

    def _encode(self, event: dict[str, Any], seq: int, stamp: int, ordinal: int) -> bytes:
        # Intern invariant JSON metadata. Keep up to four changing integer
        # fields inline, including group sequence, iteration and invocation.
        fields = {}
        keys = []
        counters = [0, 0, 0, 0]
        scalar = True
        for key, value in event.items():
            if type(key) is not str:
                raise TypeError("Diagnostic field names must be strings")
            if key in ("seq", "time_ns", "critical"):
                continue
            if (
                type(value) is int
                and len(keys) < 4
                and -(1 << 63) <= value < (1 << 63)
                and key not in ("rank", "global_rank", "local_rank", "world_size")
            ):
                counters[len(keys)] = value
                keys.append(key)
            else:
                fields[key] = value
                scalar = scalar and type(value) in _SCALARS
        # Never retain caller-owned containers, tensors or graphs. Only the
        # variable integers and a reference to immutable metadata are queued.
        template = (
            (tuple(keys), tuple(fields.items()))
            if scalar
            else _DEFINITION.encode([keys, fields]).encode()
        )
        entry = self._ids.get(template)
        if entry is None:
            definition = (
                template
                if isinstance(template, bytes)
                else _DEFINITION.encode([keys, fields]).encode()
            )
            entry = self._define(template, definition)
        return self._pack(entry, seq, stamp, ordinal, counters)

    def _define(self, template: tuple | bytes, definition: bytes) -> tuple[int, bytes]:
        identifier = self._next_id
        prefix = f"[1,{identifier},".encode() + definition
        line = prefix + f",{zlib.crc32(prefix)}]\n".encode()
        self._next_id += 1
        if identifier <= _CACHE_SIZE:
            self._ids[template] = (identifier, line)
        return identifier, line

    def _pack(
        self, entry: tuple[int, bytes], seq: int, stamp: int, ordinal: int,
        counters: list[int] | tuple[int, ...],
    ) -> bytes:
        identifier, line = entry
        if ordinal and identifier not in self._published:
            # Make a critical definition visible before its first ring use.
            if self._definitions.write(line) != len(line):
                raise OSError("Short diagnostic definition write")
            if identifier <= _CACHE_SIZE:
                self._published.add(identifier)
        self._templates[identifier] = line
        return _BODY.pack(seq, ordinal, stamp, identifier, *counters)

    def _publish(self, slot: int, body: bytes) -> None:
        offset = slot * _SIZE
        _WORD.pack_into(self._ring, offset, _MASK)
        self._ring[offset + _WORD.size : offset + _SIZE] = body[_WORD.size :] + _CRC.pack(
            zlib.crc32(body)
        )
        self._ring[offset : offset + _WORD.size] = body[: _WORD.size]

    def _submit(self, *, block: bool) -> None:
        first = self._seq - len(self._pending) + 1
        rows = self._pending
        if self._gap_start:
            # Definition zero is reserved for an inclusive history gap.
            rows.insert(0, _BODY.pack(self._gap_start, first - 1, 0, 0, 0, 0, 0, 0))
        try:
            self._queue.put((self._templates, rows), block=block)
            self.queue_high_water = max(self.queue_high_water, self._queue.qsize())
            self._gap_start = 0
        except Full:
            self._gap_start = self._gap_start or first
            self.dropped += self._seq - first + 1
            _DROPS.pack_into(
                self._ring,
                _HEADER.size + _PROGRESS.size,
                self._gap_start,
                self._seq,
                self._gap_start ^ _MASK,
                self._seq ^ _MASK,
            )
        self._pending = []
        self._templates = {}

    def _write(self) -> None:
        # Continue consuming after an I/O failure so a blocked producer and
        # orderly close cannot deadlock behind a dead writer.
        while (block := self._queue.get()) is not None:
            if self._error is not None:
                continue
            try:
                templates, rows = block
                # Length-prefix this block's definitions for independent
                # recovery, even when the ring and its dictionary are gone.
                definitions = b"".join(templates.values())
                encoded = _WORD.pack(len(definitions)) + definitions + b"".join(rows)
                data = zlib.compress(encoded, level=1)
                frame = _BLOCK.pack(_BLOCK_MAGIC, len(data), zlib.crc32(data)) + data
                if self._history.write(frame) != len(frame):
                    raise OSError("Short diagnostic history write")
                self.history_bytes += len(encoded)
            except Exception as error:
                self._error = error

    def close(self) -> None:
        """Drain all queued history, including trailing loss ranges."""
        with self._lock:
            if self._ring.closed:
                return
            if self._pending or self._gap_start:
                self._submit(block=True)
            self._queue.put(None)
            self._thread.join()
            self._files.close()
            if self._error is not None:
                raise OSError("Failed to write diagnostic history") from self._error


def _definitions(
    lines: Iterable[bytes], errors: list[dict[str, Any]], source: str,
    needed: set[int] | None = None,
) -> dict[int, tuple[list[str], dict[str, Any]]]:
    definitions = {}
    for number, line in enumerate(lines, 1):
        try:
            version, identifier, (keys, fields), crc = json.loads(line)
            if (
                version != 1
                or type(identifier) is not int
                or identifier <= 0
                or identifier in definitions
                or not line.endswith(b"\n")
                or not isinstance(keys, list)
                or not all(isinstance(k, str) for k in keys)
                or len(keys) > 4
                or not isinstance(fields, dict)
                or crc != zlib.crc32(line.rsplit(b",", 1)[0])
            ):
                raise ValueError
            if needed is None or identifier in needed:
                definitions[identifier] = (keys, fields)
        except (TypeError, ValueError):
            errors.append({"kind": "corrupt", "source": source, "reason": f"definition {number}"})
    return definitions


def _decode_block(data: bytes, errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    raw = zlib.decompress(data)
    if len(raw) < _WORD.size:
        raise ValueError("Truncated block")
    (size,) = _WORD.unpack_from(raw)
    offset = _WORD.size + size
    if offset > len(raw) or (len(raw) - offset) % _BODY.size:
        raise ValueError("Invalid block length")
    lines = raw[_WORD.size : offset].splitlines(keepends=True)
    definitions = _definitions(lines, errors, "events.zlib")
    rows = []
    for seq, ordinal, stamp, identifier, *counters in _BODY.iter_unpack(memoryview(raw)[offset:]):
        if not identifier:
            rows.append({"kind": "gap", "seq": seq, "end_seq": ordinal, "reason": "backpressure"})
        elif identifier in definitions:
            keys, fields = definitions[identifier]
            row = dict(fields, seq=seq, critical=bool(ordinal), time_ns=stamp)
            row.update(zip(keys, counters))
            rows.append(row)
        else:
            raise ValueError("Missing definition")
    return rows


def _read_history(path: Path, errors: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    try:
        with path.open("rb") as file:
            limit = file.seek(0, 2)
            file.seek(0)
            while (offset := file.tell()) < limit:
                header = file.read(_BLOCK.size)
                if len(header) == _BLOCK.size:
                    magic, size, crc = _BLOCK.unpack(header)
                    if magic == _BLOCK_MAGIC and size <= limit - file.tell():
                        data = file.read(size)
                        if zlib.crc32(data) == crc:
                            try:
                                yield from _decode_block(data, errors)
                                continue
                            except (ValueError, zlib.error):
                                pass
                errors.append({"kind": "corrupt", "source": path.name, "reason": f"block at {offset}"})
                # Resynchronize even if the next frame marker straddles a chunk.
                file.seek(offset + 1)
                while file.tell() < limit:
                    start = file.tell()
                    chunk = file.read(min(65536, limit - start))
                    found = chunk.find(_BLOCK_MAGIC)
                    if found >= 0:
                        file.seek(start + found)
                        break
                    if len(chunk) < len(_BLOCK_MAGIC):
                        return
                    file.seek(1 - len(_BLOCK_MAGIC), 1)
    except OSError as error:
        errors.append({"kind": "corrupt", "source": path.name, "reason": str(error)})


def _read_ring(
    directory: Path, errors: list[dict[str, Any]], gaps: dict[int, int]
) -> tuple[int, list[dict[str, Any]]]:
    data = (directory / "flight_recorder.bin").read_bytes()
    if len(data) < _SIZE or data[:8] != _MAGIC:
        raise ValueError("Invalid ring header")
    # Snapshot the ring before reading its dictionary so a concurrent writer
    # cannot publish a slot newer than the dictionary seen by this reader.
    _, capacity = _HEADER.unpack_from(data)
    slots = range(1, min(capacity + 3, len(data) // _SIZE))
    needed = {_BODY.unpack_from(data, slot * _SIZE)[3] for slot in slots}
    with (directory / "definitions.jsonl").open("rb") as file:
        definitions = _definitions(file, errors, "definitions.jsonl", needed)
    latest, check = _PROGRESS.unpack_from(data, _HEADER.size)
    if latest ^ check != _MASK:
        errors.append({"kind": "corrupt", "source": "flight_recorder.bin", "reason": "progress"})
        latest = 0
    first, last, check_first, check_last = _DROPS.unpack_from(data, _HEADER.size + _PROGRESS.size)
    if first ^ check_first == _MASK and last ^ check_last == _MASK:
        gaps[first] = last
    if len(data) != (capacity + 3) * _SIZE:
        errors.append({"kind": "corrupt", "source": "flight_recorder.bin", "reason": "size"})
    entries: list[tuple[int, dict[str, Any]]] = []
    failure = []
    for slot in slots:
        start = slot * _SIZE
        seq, ordinal, stamp, identifier, *counters = _BODY.unpack_from(data, start)
        if not seq and not any(data[start : start + _SIZE]):
            continue
        (crc,) = _CRC.unpack_from(data, start + _BODY.size)
        if (
            seq in (0, _MASK)
            or crc != zlib.crc32(data[start : start + _BODY.size])
            or identifier not in definitions
        ):
            errors.append(
                {
                    "kind": "corrupt",
                    "source": "flight_recorder.bin",
                    "reason": f"unpublished or invalid slot {slot}",
                }
            )
            continue
        keys, fields = definitions[identifier]
        row = dict(fields, seq=seq, critical=True, time_ns=stamp)
        row.update(zip(keys, counters))
        if slot == 1:
            failure.append(row)
        else:
            entries.append((ordinal, row))
    entries.sort(key=lambda pair: pair[0])
    return latest, failure + [row for _, row in entries[-capacity:]]


def _archive_events(archive: Path) -> Iterator[dict[str, Any]]:
    """Decode a gzip JSON array without loading the array into memory."""
    decoder = json.JSONDecoder()
    pending = ""
    state = "start"
    with gzip.open(archive, "rt", encoding="utf-8") as stream:
        while chunk := stream.read(65536):
            data = pending + chunk
            pos = 0
            while pos < len(data):
                char = data[pos]
                if char.isspace():
                    pos += 1
                    continue
                if state == "start" and char == "[":
                    state = "first"
                elif state in ("first", "separator") and char == "]":
                    state = "end"
                elif state == "separator" and char == ",":
                    state = "next"
                elif state in ("first", "next") and char == "{":
                    try:
                        row, pos = decoder.raw_decode(data, pos)
                    except json.JSONDecodeError:
                        # Preserve only the record split at this chunk boundary.
                        break
                    yield row
                    state = "separator"
                    continue
                else:
                    raise ValueError("Invalid event archive")
                pos += 1
            pending = data[pos:]
    if state != "end" or pending:
        raise ValueError("Incomplete event archive")


def iter_events(directory: Path) -> Iterator[dict[str, Any]]:
    """Merge one history block at a time with the bounded ring snapshot.

    Gaps are inclusive. Unsequenced corruption markers follow the timeline.
    A live reader may see an unflushed tail.
    """
    directory = Path(directory)
    archive = directory / "events.json.gz"
    if not (directory / "flight_recorder.bin").exists() and archive.exists():
        try:
            yield from _archive_events(archive)
        except (OSError, EOFError, ValueError, zlib.error) as error:
            yield {"kind": "corrupt", "source": archive.name, "reason": str(error)}
        return

    errors: list[dict[str, Any]] = []
    gaps: dict[int, int] = {}
    try:
        latest, critical = _read_ring(directory, errors, gaps)
    except (OSError, ValueError) as error:
        errors.append({"kind": "corrupt", "source": "flight_recorder.bin", "reason": str(error)})
        latest, critical = 0, []
    for first, last in gaps.items():
        critical.append({"kind": "gap", "seq": first, "end_seq": last})
        latest = max(latest, last)
    critical.sort(key=lambda row: row["seq"])
    history = _read_history(directory / "events.zlib", errors)
    records = merge(history, critical, key=lambda row: row["seq"])
    expected = 1
    dropped_until = 0
    end_marker = {"seq": latest + 1}
    for row in chain(records, (end_marker,)):
        seq = row["seq"]
        if seq > expected:
            if expected <= dropped_until:
                end = min(seq - 1, dropped_until)
                yield {"kind": "gap", "seq": expected, "end_seq": end, "reason": "backpressure"}
                expected = end + 1
            if expected < seq:
                yield {"kind": "gap", "seq": expected, "end_seq": seq - 1, "reason": "unavailable"}
                expected = seq
        if row is end_marker:
            break
        if row.get("kind") == "gap":
            dropped_until = max(dropped_until, row["end_seq"])
        elif seq >= expected:
            yield row
            expected = seq + 1
    yield from errors


def read_events(directory: Path) -> list[dict[str, Any]]:
    """Materialize a rank's recovered events. Use iter_events for large histories."""
    return list(iter_events(directory))
