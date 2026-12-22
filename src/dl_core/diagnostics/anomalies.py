"""Offline comparison of anomaly records across ranks.

Training batches are matched by iteration, evaluations by phase and evaluation
ID, and collectives by group sequence. Evaluation batches are never paired, and
clock values from different ranks are never compared.
"""

from __future__ import annotations

from itertools import groupby
import json
import sqlite3
from typing import Any

_EVALUATIONS = 100
_CALLS = 8
_TOTALS = (
    "reason", "batches", "samples", "data_wait_ns", "work_ns", "elapsed_ns",
    "finalize_ns", "total_ns", "armed", "traced",
)
_COVERAGE = (
    "Evaluation shards can be uneven. Their batches are not matched across ranks.",
    "Finalization and collective times include waiting for peers. With submission_only, "
    "they cover host submission and can miss device work and waits.",
    "An armed peer can slow shared calls or host resources. Overlap is not proof of a cause.",
    "Suppressed alerts have counts but no location. A rank without alerts may still be slow.",
)


def new_evidence() -> dict[str, Any]:
    """Return empty anomaly state for one rank's history."""
    return {"incidents": {}, "suppressed": None, "evaluation": None}


def collect(index: sqlite3.Connection, rank: int, evidence: dict[str, Any], event: dict) -> None:
    """Fold an anomaly or evaluation record into one rank's bounded state."""
    status = event["status"]
    if event["kind"] == "evaluation":
        key = event["phase"], event["evaluation"]
        # Collectives recorded after the local shard belong to its finalization.
        evidence["evaluation"] = key if status == "local" else None
        # Later records extend earlier ones. A retry reuses the evaluation ID.
        index.execute("INSERT OR REPLACE INTO evaluations VALUES (?, ?, ?, ?)",
                      (*key, rank, json.dumps(event)))
        return
    if status == "suppressed":
        evidence["suppressed"] = event["counts"]
        return
    incidents = evidence["incidents"]
    incident = incidents.setdefault(event.get("id") or f"spike {len(incidents)}", {
        "id": event.get("id"), "status": None, "reason": None, "evaluation": None,
        "alert": None, "attempts": None, "found": None,
    })
    if status in ("spike", "open"):
        incident.update(alert=event["alert"], evaluation=event.get("evaluation"))
    elif status == "captured":
        incident.update(attempts=event["attempts"], found=event["found"])
    if status in ("spike", "closed", "incomplete"):
        incident.update(status=status, reason=event.get("reason"))


def correlate(
    index: sqlite3.Connection, evidence: dict[int, dict[str, Any]], ranks: dict[str, dict],
) -> dict[str, Any] | None:
    """Relate alerts, armed peers, evaluations and collectives, or return None without records."""
    total, = index.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT phase, step FROM evaluations)"
    ).fetchone()
    if not total and not any(e["incidents"] or e["suppressed"] for e in evidence.values()):
        return None

    incidents = [
        {"rank": rank, **incident}
        for rank, local in evidence.items() for incident in local["incidents"].values()
    ]
    index.execute(
        "INSERT INTO windows SELECT DISTINCT phase, step FROM evaluations "
        "ORDER BY step DESC, phase LIMIT ?", (_EVALUATIONS,),
    )
    index.executemany("INSERT OR IGNORE INTO windows VALUES (?, ?)",
                      {window for item in incidents if (window := _window(item))})
    calls = _collectives(index)
    evaluations = _evaluations(index, ranks, calls)

    reported = []
    for item in incidents:
        window = _window(item)
        row = dict(item, status=item["status"] or _unfinished(ranks[str(item["rank"])]))
        # Without a location, overlap with peers is unknown rather than absent.
        row["also_alerted"] = row["possible_interference"] = None
        if window is not None:
            peers = [peer for peer in incidents if peer["rank"] != item["rank"]]
            row["also_alerted"] = sorted({p["rank"] for p in peers if _window(p) == window})
            row["possible_interference"] = [
                {"rank": p["rank"], "id": p["id"], "end_known": p["attempts"] is not None}
                for p in peers if _may_overlap(p, item)
            ]
            if window[0] == "train":
                row.update(calls.get(window, {"collectives": [], "omitted_collectives": 0}))
        reported.append(row)

    uncertain = {int(rank) for rank, state in ranks.items()
                 if state["status"] == "missing" or state["gap_count"]}
    uncertain.update(item["rank"] for item in incidents if item["alert"] is None)
    return {
        "incidents": reported, "evaluations": evaluations,
        "omitted_evaluations": total - len(evaluations),
        # An orderly exit always writes nonzero counts. Otherwise they are unknown.
        "suppressed": {
            str(rank): local["suppressed"] or (
                {} if ranks[str(rank)]["status"] == "finished" and rank not in uncertain else None
            ) for rank, local in evidence.items()
        },
        "uncertain_ranks": sorted(uncertain),
        "coverage": [*_COVERAGE, *(
            f"Rank {rank}: missing records may hide alerts or armed batches."
            for rank in sorted(uncertain)
        )],
    }


def _unfinished(rank: dict[str, Any]) -> str:
    """Tell a stopped or still running rank from one that lost its closing record."""
    return "unrecorded" if rank["status"] == "finished" else "interrupted"


def _window(incident: dict[str, Any]) -> tuple[str, int] | None:
    """Return a location that has the same meaning on every rank."""
    alert = incident["alert"]
    if alert is None:
        return None
    step = alert["iteration"] if alert["phase"] == "train" else incident["evaluation"]
    return None if step is None else (alert["phase"], step)


def _may_overlap(peer: dict[str, Any], incident: dict[str, Any]) -> bool:
    """Check whether a peer's armed batches may have affected an alert's evidence."""
    alert = incident["alert"]
    if (peer["id"] is None or peer["alert"] is None or peer["attempts"] == 0
            or peer["alert"]["phase"] != alert["phase"]):
        return False
    if alert["phase"] != "train":
        return _window(peer) == _window(incident)
    # Drift compares the last 16 batches. Repeated alerts use the detector's window.
    batches = {"spike": 1, "drift": 16}.get(alert["kind"], alert["eligible"])
    start = peer["alert"]["iteration"] + 1
    return start <= alert["iteration"] and (
        peer["attempts"] is None or start + peer["attempts"] > alert["iteration"] - batches + 1
    )


def _collectives(index: sqlite3.Connection) -> dict[tuple[str, int], dict[str, Any]]:
    """Match calls in the selected windows by group sequence, then check their identity."""
    result: dict[tuple[str, int], dict[str, Any]] = {}
    selected = set(index.execute("SELECT phase, step FROM windows"))
    # Include a peer's side of a matched call even if its own location was lost.
    rows = index.execute("""
        SELECT name, seq, rank, phase, step, duration, event FROM calls
        WHERE (name, seq) IN (SELECT name, seq FROM calls JOIN windows USING (phase, step))
        ORDER BY name, seq, rank
    """)
    for (group, sequence), batch in groupby(rows, lambda row: row[:2]):
        windows = set()
        durations = {}
        events = []
        for _, _, rank, phase, step, duration, event in batch:
            windows.add((phase, step))
            durations[str(rank)] = duration  # None if no return was recorded.
            events.append(json.loads(event))
        first = events[0]
        unrecorded = sorted(set(first["members"]) - {int(rank) for rank in durations})
        same = len({(event["operation"], event["site"]) for event in events}) == 1
        call = {
            "group": group, "group_seq": sequence,
            "operation": first["operation"] if same else None,
            "site": first["site"] if same else None,
            "status": "mismatched" if not same else "partial" if unrecorded else "matched",
            "submission_only": any(
                event.get("async_op") or event.get("device") not in (None, "cpu")
                for event in events
            ),
            "duration_ns": durations, "unrecorded": unrecorded,
        }
        for window in windows & selected:
            found = result.setdefault(window, {"collectives": [], "omitted_collectives": 0})
            found["collectives"].append(call)
            if len(found["collectives"]) > _CALLS:
                found["collectives"].remove(min(found["collectives"], key=_priority))
                found["omitted_collectives"] += 1
    return result


def _priority(call: dict[str, Any]) -> tuple[bool, int]:
    """Prefer calls that did not finish everywhere, then the longest."""
    durations = call["duration_ns"].values()
    return (
        call["status"] != "matched" or None in durations,
        max(duration or 0 for duration in durations),
    )


def _evaluations(
    index: sqlite3.Connection, ranks: dict[str, dict],
    calls: dict[tuple[str, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Place rank-local totals side by side without treating uneven shards as a fault."""
    result = []
    rows = index.execute(
        "SELECT phase, step, rank, event FROM evaluations JOIN windows USING (phase, step) "
        "ORDER BY step, phase, rank"
    )
    for (phase, step), batch in groupby(rows, lambda row: row[:2]):
        peers = {}
        for _, _, rank, event in batch:
            event = json.loads(event)
            status = event["status"]
            if status == "local":
                status = _unfinished(ranks[str(rank)])
            peers[str(rank)] = {
                "status": "finished" if status == "end" else status,
                **{key: event[key] for key in _TOTALS},
            }
        # Partial shards say nothing about how the data was divided.
        counts = {
            (row["batches"], row["samples"]) for row in peers.values()
            if row["elapsed_ns"] is not None
        }
        result.append({
            "phase": phase, "evaluation": step, "iteration": event["iteration"],
            "uneven": len(counts) > 1, "ranks": peers,
            "unrecorded": sorted(int(rank) for rank in ranks.keys() - peers.keys()),
            **calls.get((phase, step), {"collectives": [], "omitted_collectives": 0}),
        })
    return result
