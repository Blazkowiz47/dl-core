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

from .anomalies import collect, correlate, new_evidence, render
from .recorder import iter_events
from .session import attempt_lock

_COMPARE = (
    "members", "operation", "op", "src", "dst", "group_src", "group_dst",
    "phase", "stage", "component_type", "component_name", "site", "dtype", "device",
    "metric_fields", "evaluation",
)


def compare_ranks(histories: dict[int, Iterable[dict]]) -> dict[str, Any]:
    """Compare observed group sequences, independently of local batch counts."""
    # A private temporary database lets one rank drain at a time, even when
    # subgroup membership and the ordering of unrelated calls differ.
    with closing(sqlite3.connect("")) as index:
        index.execute(
            "CREATE TABLE calls (name TEXT, seq INTEGER, rank INTEGER, position INTEGER, "
            "event TEXT, phase TEXT, step INTEGER, duration INTEGER, "
            "PRIMARY KEY(name, seq, rank)) WITHOUT ROWID"
        )
        index.execute(
            "CREATE TABLE evaluations (phase TEXT, step INTEGER, rank INTEGER, event TEXT, "
            "PRIMARY KEY(phase, step, rank)) WITHOUT ROWID"
        )
        index.execute(
            "CREATE TABLE windows (phase TEXT, step INTEGER, PRIMARY KEY(phase, step)) WITHOUT ROWID"
        )
        index.execute(
            "CREATE TABLE paths (phase TEXT, evaluation INTEGER, iteration INTEGER, "
            "rank INTEGER, seq INTEGER, step INTEGER, route TEXT, edges TEXT)"
        )
        return _summarize(histories, index)


def _compare_paths(index: sqlite3.Connection) -> dict:
    """Compare complete producer sets. Never align uneven shards by local batch index."""
    result = {
        "first_difference": None, "differences": 0, "comparable": 0,
        "unknown": 0, "unpaired": 0, "different_routes": 0,
        "window_pattern_changes": 0, "first_window_change": None, "truncated_windows": 0,
    }
    # Collapse duplicate routes on disk before reading a potentially long
    # evaluation. Multiple observations of a training iteration on one rank
    # cannot establish one-to-one batch correspondence across ranks.
    rows = index.execute("""
        WITH patterns AS (
            SELECT phase, evaluation, iteration, rank, MIN(seq) AS first_seq,
                   MIN(step) AS step, route, edges, COUNT(*) AS n
            FROM paths GROUP BY phase, evaluation, iteration, rank, route, edges
        )
        SELECT phase, evaluation, iteration, rank, step, route, edges,
               SUM(n) OVER (PARTITION BY phase, evaluation, iteration, rank)
        FROM patterns ORDER BY MIN(first_seq) OVER (PARTITION BY phase, evaluation, iteration),
            phase, evaluation, iteration, rank, step
    """)
    for key, batch in groupby(rows, lambda row: row[:3]):
        phase, evaluation, iteration = key
        observations: dict[int, dict] = {}
        repeated = False
        truncated = False
        for _, _, _, rank, step, route, edges, count in batch:
            repeated |= count > 1
            patterns = observations.setdefault(rank, {})
            # Limit distinct examples retained for a single evaluation window.
            if len(patterns) < 256:
                patterns[(route, edges)] = step
            else:
                truncated = True
        if truncated:
            result["truncated_windows"] += 1
            continue
        if len(observations) < 2:
            result["unpaired"] += 1
            continue
        location = dict(phase=phase, evaluation=evaluation, iteration=iteration)
        if repeated:
            result["unpaired"] += 1
            patterns = {}
            for rank, observed in observations.items():
                known = {}
                for (route, edges), step in observed.items():
                    path = json.loads(edges)
                    for producer, output, consumer, name, evidence, _ in path:
                        if evidence in ("unknown", "ambiguous", "mutated"):
                            result["unknown"] += 1
                            continue
                        known.setdefault((route, consumer, name), {}).setdefault(
                            (producer, output), (step, evidence)
                        )
                if known:
                    patterns[rank] = known
            if len(patterns) > 1:
                for route, consumer, name in sorted(set.intersection(*(set(v) for v in patterns.values()))):
                    observed = {r: p[route, consumer, name] for r, p in patterns.items()}
                    if len({frozenset(sources) for sources in observed.values()}) == 1:
                        continue
                    result["window_pattern_changes"] += 1
                    if result["first_window_change"] is None:
                        calls = json.loads(route)
                        result["first_window_change"] = {
                            **location, "consumer": calls[consumer], "input": name,
                            "ranks": {str(r): [
                                dict(ordinal=p, producer=calls[p], output=k, step=s, evidence=e)
                                for (p, k), (s, e) in sources.items()
                            ] for r, sources in observed.items()},
                        }
                    break
            continue
        routes = {next(iter(paths))[0] for paths in observations.values()}
        if len(routes) != 1:
            result["different_routes"] += 1
            continue
        calls = json.loads(routes.pop())
        inputs: dict[tuple, dict] = {}
        for rank, observed in observations.items():
            (_, edges), step = next(iter(observed.items()))
            for producer, output, consumer, name, evidence, operation in json.loads(edges):
                origins = inputs.setdefault((consumer, name), {})
                sources = origins.setdefault(str(rank), [])
                sources.append(dict(
                    producer=producer, component=calls[producer] if producer is not None else None,
                    output=output, evidence=evidence, operation=operation, step=step,
                ))
        for (consumer, name), origins in sorted(inputs.items()):
            if len(origins) != len(observations) or any(
                source["evidence"] in ("unknown", "ambiguous", "mutated")
                for sources in origins.values() for source in sources
            ):
                result["unknown"] += 1
                continue
            result["comparable"] += 1
            producers = {frozenset((e["producer"], e["output"]) for e in sources)
                         for sources in origins.values()}
            if len(producers) > 1:
                result["differences"] += 1
                if result["first_difference"] is None:
                    downstream = {}
                    for rank, paths in observations.items():
                        _, edges = next(iter(paths))
                        affected = {consumer}
                        for source, _, target, _, kind, _ in json.loads(edges):
                            if source in affected and kind not in ("unknown", "ambiguous", "mutated"):
                                affected.add(target)
                        downstream[str(rank)] = [calls[i] for i in sorted(affected - {consumer})]
                    result["first_difference"] = {
                        **location, "consumer": calls[consumer], "ordinal": consumer,
                        "input": name, "ranks": origins, "downstream": downstream,
                    }
    return result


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
    evidence: dict[int, dict[str, Any]] = {}
    for rank, events in sorted(histories.items()):
        local = evidence[rank] = new_evidence()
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
            elif kind == "tensor_path" and not event["failed"]:
                index.execute(
                    "INSERT INTO paths VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (event["phase"], event["evaluation"], event["iteration"], rank,
                     event["seq"], event["step"], json.dumps(event["route"]),
                     json.dumps(event["edges"])),
                )
            elif kind in {"anomaly", "evaluation"}:
                collect(index, rank, local, event)
            elif kind == "collective_input":
                summary["last_collective_input"] = event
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
                        # Locate training by iteration and evaluation by its finalization.
                        # Calls inside uneven evaluation batches have no shared location.
                        step = event.get("iteration") if event.get("phase") == "train" else None
                        window = local["evaluation"] or ("train", step)
                        inserted = index.execute(
                            "INSERT OR IGNORE INTO calls VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                            (group, sequence, rank, position,
                             json.dumps(event, separators=(",", ":")), *window),
                        )
                        position += inserted.rowcount
                        progress[peer] = max(progress.get(peer, 0), sequence)
                    if status == "return":
                        index.execute(
                            "UPDATE calls SET duration = ? WHERE name = ? AND seq = ? AND rank = ?",
                            (event.get("duration_ns"), group, sequence, rank),
                        )
                elif status == "enter":
                    summary["unknown_groups"] += 1
                if status == "enter":
                    summary["last_entered"] = event
                    summary.pop("last_collective_input", None)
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
        "tensor_flow": _compare_paths(index),
        "anomalies": correlate(index, evidence, ranks),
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
            # The incident history covers these batch rows. Keep them out of the page.
            tails[rank].append(row if row["kind"] != "anomaly" else {
                key: value for key, value in row.items() if key not in ("before", "steps", "after")
            })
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
    for name in ("report.json", "timeline.json", "performance.json", "execution_graph.html"):
        if name in ("report.json", "timeline.json") or (attempt / name).is_file():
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
    flow = summary["tensor_flow"]
    html.append(f"<h2>Tensor flow</h2><p>{flow['differences']} producer differences "
                f"across {flow['comparable']} comparable inputs. "
                f"{flow['unknown']} unresolved observations. "
                f"{flow['window_pattern_changes']} windows with different observed patterns. "
                "Rank-specific branches can be intentional.</p>")
    if flow["first_window_change"]:
        html.append("<h3>First window with different producer sets</h3><pre>" +
                    escape(json.dumps(flow["first_window_change"], indent=2)) + "</pre>")
    if flow["truncated_windows"]:
        html.append(f"<p>Skipped {flow['truncated_windows']} windows exceeding the "
                    "256-pattern limit per rank.</p>")
    if flow["first_difference"]:
        html.append("<h3>First observed producer difference</h3><pre>" +
                    escape(json.dumps(flow["first_difference"], indent=2)) + "</pre>")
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
    html.extend(render(summary["anomalies"], attempt))
    html.append("<h2>Coverage</h2>")
    html.extend(f"<p>{escape(warning)}</p>" for warning in summary["coverage"])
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
