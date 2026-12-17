"""P02 history, pressure and process-kill recovery."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import subprocess
import sys
from threading import Event
from time import monotonic, sleep
import zlib

import pytest
import torch

from dl_core.diagnostics import Recorder, read_events
from dl_core.diagnostics import recorder


def test_blocking_history_round_trip_and_definition_reuse(tmp_path: Path) -> None:
    directory = tmp_path / "attempt_1" / "ranks" / "rank_3"
    writer = Recorder(directory, ring_size=2, queue_size=1, block_size=5, policy="blocking")
    assert (directory / "flight_recorder.bin").stat().st_size == 5 * 64
    shape = [2, 3]
    for i in range(32):
        seq = writer.record(
            {
                "kind": "collective",
                "rank": 3,
                "group_seq": i,
                "status": "enter",
                "time_ns": i * 20,
                "shape": shape,
                "members": [2, 3],
            },
            critical=True,
        )
        assert seq == i + 1
    shape[0] = 99
    writer.close()
    writer.close()
    events = read_events(directory)
    assert [row["group_seq"] for row in events] == list(range(32))
    assert all(row["shape"] == [2, 3] and row["critical"] for row in events)
    assert len((directory / "definitions.jsonl").read_bytes().splitlines()) == 1
    assert writer.dropped == 0 and writer.critical_count == 32
    assert writer.history_bytes > (directory / "events.zlib").stat().st_size
    with pytest.raises(RuntimeError, match="closed"):
        writer.record({})
    with pytest.raises(FileExistsError):
        Recorder(directory)
    assert read_events(directory) == events


@pytest.mark.parametrize("tail", [False, True])
def test_adaptive_overflow_gaps_split_around_ring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tail: bool
) -> None:
    gate = Event()
    original = Recorder._write

    def pause(writer: Recorder) -> None:
        gate.wait(timeout=10)
        original(writer)

    monkeypatch.setattr(Recorder, "_write", pause)
    writer = Recorder(tmp_path, queue_size=1, block_size=2)
    try:
        for i in range(1, 9 + tail):
            writer.record({"kind": "call"}, critical=i == 5)
        assert writer.queue_high_water == 1 and writer.dropped == 6
        live = read_events(tmp_path)
        assert live[:2] == [
            {"kind": "gap", "seq": 1, "end_seq": 2, "reason": "unavailable"},
            {"kind": "gap", "seq": 3, "end_seq": 4, "reason": "backpressure"},
        ]
    finally:
        gate.set()
        writer.close()
    rows = read_events(tmp_path)
    assert [row for row in rows if row["kind"] == "gap"] == [
        {"kind": "gap", "seq": 3, "end_seq": 4, "reason": "backpressure"},
        {"kind": "gap", "seq": 6, "end_seq": 8, "reason": "backpressure"},
    ]
    assert [row["seq"] for row in rows if row["kind"] == "call"] == [1, 2, 5] + (
        [9] if tail else []
    )


@pytest.mark.parametrize("torn", [False, True])
@pytest.mark.parametrize("compact", [False, True])
def test_live_wait_and_kill_during_wrap(tmp_path: Path, torn: bool, compact: bool) -> None:
    # Publish a witness outside the recorder before blocking. For the second
    # case, break the next slot's write precisely before publication.
    program = """
from pathlib import Path
import sys
from time import sleep
from dl_core.diagnostics import recorder

directory = Path(sys.argv[1])
writer = recorder.Recorder(directory, ring_size=3)
writer.record({"kind": "failure", "message": "first"})
writer.record({"kind": "failure", "message": "second"})
def enter(i):
    if sys.argv[3] == "True":
        fields = (("kind", "collective"), ("status", "enter"))
        return writer.compact("collective", fields, (1, 2, i, 0), i, critical=True)
    return writer.record({"kind": "collective", "status": "enter", "group_seq": i}, True)
for i in range(15):
    seq = enter(i)
def wait():
    (directory / "witness").write_text(str(seq))
    sleep(30)
if sys.argv[2] == "True":
    def partial(slot, body):
        offset = slot * recorder._SIZE
        recorder._WORD.pack_into(writer._ring, offset, recorder._MASK)
        writer._ring[offset + 8:offset + 24] = body[8:24]
        wait()
    writer._publish = partial
    enter(15)
else:
    wait()
"""
    child = subprocess.Popen([sys.executable, "-c", program, str(tmp_path), str(torn), str(compact)])
    try:
        witness = tmp_path / "witness"
        deadline = monotonic() + 10
        while not witness.exists() or not witness.stat().st_size:
            assert child.poll() is None and monotonic() < deadline
            sleep(0.01)
        last = int(witness.read_text())
        live = read_events(tmp_path)
        assert child.poll() is None
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)
    rows = read_events(tmp_path)
    assert rows == live
    assert rows[0]["message"] == "first"
    assert rows[1] == {"kind": "gap", "seq": 2, "end_seq": 14, "reason": "unavailable"}
    assert [row["seq"] for row in rows if row["kind"] == "collective"] == list(
        range(last - 2, last + 1)
    )
    assert sum(row["kind"] == "corrupt" for row in rows) == int(torn)
    if torn:
        assert rows[-2] == {"kind": "gap", "seq": 18, "end_seq": 18, "reason": "unavailable"}


def test_independent_blocks_survive_corruption_and_truncated_tail(tmp_path: Path) -> None:
    writer = Recorder(tmp_path, block_size=2, policy="blocking")
    for _ in range(8):
        writer.record({"kind": "step"})
    writer.close()
    path = tmp_path / "events.zlib"
    data = bytearray(path.read_bytes())
    second = data.find(recorder._BLOCK_MAGIC, 1)
    data[second + recorder._BLOCK.size] ^= 1
    path.write_bytes(data[:-1])
    rows = read_events(tmp_path)
    assert [row["seq"] for row in rows if row["kind"] == "step"] == [1, 2, 5, 6]
    assert [(row["seq"], row["end_seq"]) for row in rows if row["kind"] == "gap"] == [
        (3, 4),
        (7, 8),
    ]
    assert sum(row["kind"] == "corrupt" for row in rows) == 2


@pytest.mark.parametrize("target", ["definition", "ring"])
def test_damaged_critical_metadata_cannot_create_false_events(tmp_path: Path, target: str) -> None:
    writer = Recorder(tmp_path, ring_size=2)
    writer.record({"kind": "first"}, True)
    writer.record({"kind": "second"}, True)
    writer.close()
    (tmp_path / "events.zlib").write_bytes(b"")
    if target == "definition":
        path = tmp_path / "definitions.jsonl"
        path.write_bytes(path.read_bytes().replace(b"[1,1,", b"[2,1,"))
    else:
        path = tmp_path / "flight_recorder.bin"
        data = bytearray(path.read_bytes())
        data[2 * recorder._SIZE + 1] ^= 1
        path.write_bytes(data)
    rows = read_events(tmp_path)
    assert [row["kind"] for row in rows[:2]] == ["gap", "second"]
    assert all(row["kind"] == "corrupt" for row in rows[2:])


def test_writer_failure_drains_and_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(data: bytes, level: int) -> bytes:
        raise OSError("disk unavailable")

    monkeypatch.setattr(zlib, "compress", fail)
    writer = Recorder(tmp_path, queue_size=1, block_size=1, policy="blocking")
    for _ in range(8):
        writer.record({"kind": "step"})
    writer.record({"kind": "failure"})
    with pytest.raises(OSError, match="history") as error:
        writer.close()
    assert "disk unavailable" in str(error.value.__cause__)
    assert read_events(tmp_path)[-1]["kind"] == "failure"


def test_compacted_history_and_invalid_archive(tmp_path: Path) -> None:
    rows = [{"kind": "step", "seq": 1}]
    archive = tmp_path / "events.json.gz"
    archive.write_bytes(gzip.compress(json.dumps(rows).encode()))
    assert read_events(tmp_path) == rows
    archive.write_bytes(archive.read_bytes()[:-2])
    assert read_events(tmp_path)[0]["kind"] == "corrupt"


def test_validation_precedes_allocation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="policy"):
        Recorder(tmp_path, policy="other")
    with pytest.raises(ValueError, match="positive"):
        Recorder(tmp_path, ring_size=0)
    assert not list(tmp_path.iterdir())


def test_reject_graphs_and_bound_template_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recorder, "_CACHE_SIZE", 2)
    writer = Recorder(tmp_path, ring_size=4)
    try:
        with pytest.raises(TypeError):
            writer.record({"kind": "data", "output": [torch.ones(1, requires_grad=True)]})
        with pytest.raises(ValueError, match="reserved"):
            writer.record({"kind": "gap"})
        for i in range(8):
            assert writer.record({"kind": "scope", "site": str(i)}, True) == i + 1
        assert len(writer._ids) == len(writer._published) == 2
        assert [row["site"] for row in read_events(tmp_path)[1:]] == ["4", "5", "6", "7"]
    finally:
        writer.close()
    assert [row["site"] for row in read_events(tmp_path)] == list("01234567")


def test_each_block_contains_its_own_definitions(tmp_path: Path) -> None:
    writer = Recorder(tmp_path, block_size=1, policy="blocking")
    for i in range(6):
        writer.record({"kind": "scope", "iteration": i, "payload": {"a": 2}}, critical=i % 2 == 1)
    writer.close()
    (tmp_path / "definitions.jsonl").unlink()
    rows = read_events(tmp_path)
    assert [row["iteration"] for row in rows[:-1]] == list(range(6))
    assert rows[-1]["kind"] == "corrupt"
