"""Offline reconstruction and maintenance of one diagnostics attempt."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from contextlib import closing
import gzip
import hashlib
from html import escape
from itertools import groupby
import json
from pathlib import Path
import re
import shutil
import sqlite3
from tempfile import NamedTemporaryFile
from typing import Any

from .recorder import iter_events
from .session import attempt_lock

_COMPARE = (
    "members", "operation", "op", "src", "dst", "group_src", "group_dst",
    "phase", "stage", "component_type", "component_name", "site", "dtype", "device",
)


def compare_ranks(histories: dict[int, Iterable[dict]]) -> dict[str, Any]:
    """Compare observed group sequences, independently of local batch counts."""
    # A private temporary database lets one rank drain at a time, even when
    # subgroup membership and the ordering of unrelated calls differ.
    with closing(sqlite3.connect("")) as index:
        index.execute(
            "CREATE TABLE calls (name TEXT, seq INTEGER, rank INTEGER, position INTEGER, "
            "event TEXT, PRIMARY KEY(name, seq, rank)) WITHOUT ROWID"
        )
        return _summarize(histories, index)


def _summarize(histories: dict[int, Iterable[dict]], index: sqlite3.Connection) -> dict[str, Any]:
    ranks: dict[str, dict] = {}
    progress: dict[tuple[str, int], int] = {}
    coverage = [
        "Cached aliases, compiled operations and native DDP collectives may be invisible.",
        "Times are rank-local host times. A waiting rank may be slow or interrupted.",
        "Ordering across process groups is estimated from local entry order.",
    ]
    slowest = None
    expected = set(histories)
    for rank, events in sorted(histories.items()):
        summary = {
            "status": "missing", "last_entered": None,
            "last_returned": None, "last_completed": None, "first_failure": None,
            "last_scope": None, "gaps": [], "gap_count": 0, "unknown_groups": 0,
        }
        ranks[str(rank)] = summary
        position = 0
        for event in events:
            if summary["status"] == "missing":
                summary["status"] = "interrupted"
            kind, status = event["kind"], event.get("status")
            if status in {"error", "failed", "exception"} or kind in {"failure", "exception"}:
                summary["first_failure"] = summary["first_failure"] or event
                summary["status"] = "failed"
            if kind in {"gap", "corrupt"}:
                summary["gap_count"] += 1
                if len(summary["gaps"]) < 100:
                    summary["gaps"].append(event)
            elif kind == "session":
                expected.update(range(event["world_size"]))
                if status == "end":
                    summary["status"] = "finished"
            elif kind == "scope":
                if status == "begin":
                    summary["last_scope"] = event
                elif event.get("component_type") and event.get("duration_ns", 0) > (
                    slowest["duration_ns"] if slowest else 0
                ):
                    slowest = event
            elif kind == "collective":
                if event["members"]:
                    expected.update(event["members"])
                    group, sequence = event["group"], event["group_seq"]
                    peer = (group, rank)
                    # A retained return, completion or error identifies the same
                    # call even if the preceding entry has been overwritten.
                    if progress.get(peer) != sequence:
                        inserted = index.execute(
                            "INSERT OR IGNORE INTO calls VALUES (?, ?, ?, ?, ?)",
                            (group, sequence, rank, position, json.dumps(event, separators=(",", ":"))),
                        )
                        position += inserted.rowcount
                        progress[peer] = max(progress.get(peer, 0), sequence)
                elif status == "enter":
                    summary["unknown_groups"] += 1
                if status == "enter":
                    summary["last_entered"] = event
                    summary["status"] = "waiting"
                elif status == "return":
                    summary["status"] = "returned"
                    summary["last_returned"] = event
                    if not event.get("async_op"):
                        summary["last_completed"] = event
                elif status == "complete":
                    summary["last_completed"] = event
        if summary["gaps"]:
            coverage.append(f"Rank {rank}: missing or corrupt records. Earlier calls may be absent.")
        if summary["unknown_groups"]:
            coverage.append(f"Rank {rank}: {summary['unknown_groups']} calls on unknown process groups.")
    for rank in sorted(expected - histories.keys()):
        ranks[str(rank)] = {"status": "missing"}

    # Group-local sequence is the comparison key. Local entry order provides a
    # best-effort ordering across groups without assuming synchronized clocks.
    first = None
    first_position = None
    rows = index.execute("SELECT * FROM calls ORDER BY name, seq, rank")
    for (group, sequence), batch in groupby(rows, key=lambda row: row[:2]):
        group_rows = list(batch)
        position = min(row[3] for row in group_rows)
        if first_position is not None and position >= first_position:
            continue
        entries = {row[2]: json.loads(row[4]) for row in group_rows}
        sample = next(iter(entries.values()))
        fields = [
            field for field in _COMPARE
            if any(row.get(field) != sample.get(field) for row in entries.values())
        ]
        # all_gather and all_to_all allow unequal local input lengths.
        if sample["operation"] not in {"all_gather", "all_to_all", "all_to_all_single"}:
            if any(row.get("shape") != sample.get("shape") for row in entries.values()):
                fields.append("shape")
        # Sequence numbers advance at entry. A later group sequence proves
        # participation here even if the call's metadata has been lost.
        missing = sorted(
            peer for peer in sample["members"] if progress.get((group, peer), 0) < sequence
        )
        if not fields and not missing:
            continue
        first_position = position
        first = {
            "group": group, "group_seq": sequence,
            "reason": "incompatible" if fields else "missing_peer",
            "fields": fields, "missing": missing,
            "calls": {str(rank): row for rank, row in entries.items()},
        }
    if first and first["missing"]:
        # Infer a wrong group only for mutually unmatched calls, excluding
        # ranks with gaps. Independent subgroup work is valid.
        participants = {int(rank) for rank in first["calls"]}
        for peer in first["missing"]:
            if ranks[str(peer)].get("gaps") or peer not in histories:
                continue
            candidates = index.execute(
                "SELECT name, seq, event FROM calls WHERE name != ? AND rank = ?",
                (first["group"], peer),
            )
            for other, other_seq, payload in candidates:
                row = json.loads(payload)
                if any(
                    progress.get((other, member), 0) < other_seq and not ranks[str(member)]["gaps"]
                    for member in set(row["members"]) & participants
                ):
                    first["calls"][str(peer)] = row
                    if "group" not in first["fields"]:
                        first["fields"].append("group")
                    first["reason"] = "incompatible"
                    break
    return {
        "first_divergence": first, "ranks": ranks, "slowest_component": slowest,
        "coverage": coverage,
    }


def _rank_paths(attempt: Path) -> list[Path]:
    if (attempt.is_symlink() or attempt.parent.is_symlink()
            or attempt.resolve().parent.name != "diagnostics"
            or not re.fullmatch(r"attempt_[A-Za-z0-9_][A-Za-z0-9_.-]*", attempt.name)
            or not (attempt / ".dl-core-attempt").is_file()):
        raise ValueError(f"Expected a dl-core diagnostics/attempt_<id> directory: {attempt}")
    ranks = attempt / "ranks"
    paths = sorted(path for path in ranks.glob("rank_*") if re.fullmatch("rank_[0-9]+", path.name))
    if not paths or ranks.is_symlink() or any(path.is_symlink() for path in paths):
        raise ValueError("Expected local rank directories")
    return paths


def report_attempt(attempt: Path) -> dict[str, Any]:
    """Write the rank-local timeline, comparison summary and HTML report."""
    paths = _rank_paths(attempt)
    tails: dict[int, deque[dict]] = {}
    counts: dict[int, int] = {}

    def timeline(rank: int, path: Path) -> Iterator[dict]:
        if tails:
            output.write(",")
        output.write(f'"{rank}":[')
        tails[rank] = deque(maxlen=200)
        counts[rank] = 0
        for row in iter_events(path):
            if counts[rank]:
                output.write(",")
            output.write(json.dumps(row, separators=(",", ":")))
            tails[rank].append(row)
            counts[rank] += 1
            yield row
        output.write("]")

    temporary = NamedTemporaryFile("w", dir=attempt, encoding="utf-8", delete=False)
    try:
        with temporary as output:
            output.write("{")
            histories = {int(path.name[5:]): path for path in paths}
            summary = compare_ranks({rank: timeline(rank, path) for rank, path in histories.items()})
            output.write("}")
        Path(temporary.name).replace(attempt / "timeline.json")
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    if any(attempt.glob("ranks/rank_*/performance.json")):
        from dl_core.profiling import merge_reports

        merge_reports(attempt)
    rendered = json.dumps(summary, indent=2)
    html = [
        '<!doctype html><meta charset="utf-8"><title>Diagnostics</title>',
        '<style>body{font:16px system-ui;color:#142e45;margin:2em}pre{white-space:pre-wrap}'
        'td,th{padding:.6em;text-align:left;border-bottom:1px solid #bbcdd7}'
        'summary{cursor:pointer}details{margin:1em 0}</style>',
        f"<h1>Diagnostics · {escape(attempt.name)}</h1>",
    ]
    for name in ("performance.json", "execution_graph.html", "timeline.json"):
        if name == "timeline.json" or (attempt / name).is_file():
            html.append(f'<a href="{name}">{name}</a> ')
    mismatch = summary["first_divergence"]
    if mismatch:
        html.append(f"<h2>First observed divergence · {escape(mismatch['group'])} "
                    f"#{mismatch['group_seq']}</h2>")
        if mismatch["fields"]:
            html.append(f"<p>Different {escape(', '.join(mismatch['fields']))}</p>")
        if mismatch["missing"]:
            html.append(f"<p>Missing call from ranks {mismatch['missing']}</p>")
    else:
        html.append("<h2>No divergence found among recorded collectives</h2>")
    html.append("<table><tr><th>Rank</th><th>Status</th><th>First divergent call</th>"
                "<th>Last entered</th><th>Last completed</th><th>First failure</th></tr>")
    for rank, state in summary["ranks"].items():
        html.append(f"<tr><td>{rank}</td><td>{state['status']}</td>")
        for call in (mismatch and mismatch["calls"].get(rank),
                     state.get("last_entered"), state.get("last_completed")):
            label = f"{call['group']} #{call['group_seq']} {call['operation']} · {call['site']}" if call else "—"
            html.append(f"<td>{escape(label)}</td>")
        error = (state.get("first_failure") or {}).get("error", "—")
        html.append(f"<td>{escape(error)}</td></tr>")
    html.append("</table>")
    if slowest := summary["slowest_component"]:
        html.append(f"<p>Longest observed component call · {escape(slowest['component_name'] or '')} "
                    f"on rank {slowest['rank']} took {slowest['duration_ns'] / 1e6:.3f} ms</p>")
    html.extend(f"<p>{escape(warning)}</p>" for warning in summary["coverage"])
    html.append(f"<details><summary>Full summary</summary><pre>{escape(rendered)}</pre></details>")
    for rank, events in tails.items():
        html.append(f"<details><summary>Rank {rank} · last {len(events)} "
                    f"of {counts[rank]} records</summary><pre>")
        html.extend(escape(json.dumps(row)) + "\n" for row in events)
        html.append("</pre></details>")
    for name, data in (("report.json", rendered), ("report.html", "".join(html))):
        with NamedTemporaryFile("w", dir=attempt, encoding="utf-8", delete=False) as output:
            output.write(data)
        Path(output.name).replace(attempt / name)
    return summary


def maintain_attempt(attempt: Path, *, delete: bool = False) -> None:
    """Remove one marked attempt or replace its raw recorder files with verified gzip."""
    paths = _rank_paths(attempt)
    with attempt_lock(attempt, writing=False):
        if delete:
            shutil.rmtree(attempt)
            return
        for path in paths:
            archive = path / "events.json.gz"
            ring = path / "flight_recorder.bin"
            if not ring.is_file() and archive.is_file():
                continue
            output = NamedTemporaryFile(dir=path, delete=False)
            temporary = Path(output.name)
            try:
                expected = hashlib.sha256()
                with output, gzip.open(output, "wb") as stream:
                    prefix = b"["
                    for row in iter_events(path):
                        if row["kind"] == "corrupt":
                            raise ValueError(f"Refusing to compact corrupt history: {path}")
                        data = prefix + json.dumps(row, separators=(",", ":")).encode()
                        stream.write(data)
                        expected.update(data)
                        prefix = b","
                    if prefix == b"[":
                        raise ValueError(f"Refusing to compact empty history: {path}")
                    stream.write(b"]")
                    expected.update(b"]")
                actual = hashlib.sha256()
                with gzip.open(temporary, "rb") as stream:
                    while chunk := stream.read(65536):
                        actual.update(chunk)
                if actual.digest() != expected.digest():
                    raise ValueError(f"Compaction verification failed: {path}")
                temporary.replace(archive)
            finally:
                temporary.unlink(missing_ok=True)
            for raw in (ring, path / "events.zlib", path / "definitions.jsonl"):
                raw.unlink()
