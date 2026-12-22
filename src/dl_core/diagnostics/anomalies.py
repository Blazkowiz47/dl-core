"""Offline incident history and comparison of anomaly records across ranks.

Training batches are matched by iteration, evaluations by phase and evaluation
ID, and collectives by group sequence. Evaluation batches are never paired, and
clock values from different ranks are never compared.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from html import escape
from itertools import groupby
import json
from pathlib import Path
import sqlite3
from statistics import median_high
from typing import Any

from dl_core.performance import suggest_measurement

_EVALUATIONS = 100
_CALLS = 8
_SHOWN = 100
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
    "CUDA marker times are intervals on one stream and can include idle gaps. A pending "
    "marker has no recorded result.",
)
_MEASURES = (
    ("Total ms", "wall_ns"), ("Loader wait ms", "data_wait_ns"),
    ("Next batch wait ms", "lookahead_wait_ns"), ("Preprocess ms", "preprocess_ns"),
    ("Device transfer call ms", "to_device_ns"), ("Thread CPU ms", "thread_cpu_ns"),
    ("Garbage collection ms", "gc_ns"), ("Garbage collections", "gc_count"),
    ("Minor page faults", "minor_faults"), ("Major page faults", "major_faults"),
    ("Voluntary switches", "voluntary_switches"),
    ("Involuntary switches", "involuntary_switches"),
    ("CUDA markers", "status"), ("CUDA marker gap", "reason"),
    ("CUDA transfer interval ms", "transfer_ms"), ("CUDA work interval ms", "work_ms"),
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
        "alert": None, "before": None, "attempts": None, "found": None, "steps": [],
        "after": None, "unmatched_cuda": 0, "records": [],
    })
    if "seq" in event:
        incident["records"].append(event["seq"])  # Locate the full rows in the timeline.
    if status in ("spike", "open"):
        incident.update(alert=event["alert"], evaluation=event.get("evaluation"),
                        before=_digest(event.get("before", []), event["alert"]))
    elif status == "captured":
        incident.update(attempts=event["attempts"], found=event["found"],
                        steps=[dict(step) for step in event.get("steps", [])])
    elif status == "cuda":
        # Rank and ID already select this incident. Evaluations can repeat an
        # iteration and batch, so only the start time identifies the batch.
        step = next((s for s in incident["steps"] if s["start_ns"] == event["start_ns"]), None)
        if step is None:
            incident["unmatched_cuda"] += 1
        else:
            step["detail"] = {**step.get("detail", {}), "cuda": event["cuda"]}
    if status in ("closed", "incomplete"):
        incident["after"] = _digest(event.get("after", []), incident["alert"])
    if status in ("spike", "closed", "incomplete"):
        incident.update(status=status, reason=event.get("reason"))


def _digest(rows: list[dict[str, Any]], alert: dict[str, Any] | None) -> dict[str, Any]:
    """Summarize recorded batches that the detector would compare with the alert."""
    from dl_core.profiling.detector import batch_group

    comparable = [
        row for row in rows
        if alert is not None and not (row["traced"] or row["boundary"] or row.get("armed"))
        and batch_group(row) == (alert["phase"], alert["updates"], alert["size"])
    ]
    return {
        "recorded": len(rows), "comparable": len(comparable),
        "slow": sum(row["wall_ns"] > alert["limit_ns"] for row in comparable),
        **{
            f"median_{key}": median_high(row[key] for row in comparable) if comparable else None
            for key in ("wall_ns", "data_wait_ns")
        },
    }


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
    result = {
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
    for row in reported:
        row["suggestion"] = suggest_measurement(row, result)
    return result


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
    """Check whether a peer's armed batches may have affected the alert or captured batches."""
    alert = incident["alert"]
    if (peer["id"] is None or peer["alert"] is None or peer["attempts"] == 0
            or peer["alert"]["phase"] != alert["phase"]):
        return False
    if alert["phase"] != "train":
        return _window(peer) == _window(incident)
    # Similar batches need not be consecutive, so check whole ranges of iterations.
    # Older records do not say where the evidence begins. Any earlier capture may overlap.
    begin = alert["iteration"] if alert["kind"] == "spike" else alert.get("first_iteration", 0)
    ranges = [(begin, alert["iteration"])]
    if incident["steps"]:
        captured = [step["iteration"] for step in incident["steps"]]
        ranges.append((min(captured), max(captured)))
    start = peer["alert"]["iteration"] + 1
    return any(
        start <= last and (peer["attempts"] is None or start + peer["attempts"] > first)
        for first, last in ranges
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


def render(anomalies: dict[str, Any] | None, attempt: Path) -> list[str]:
    """Return HTML for the incident history, leaving per-rank values to report.json."""
    html = ["<h2>Performance anomalies</h2>"]
    if anomalies is None:
        return [*html, "<p>No anomaly or evaluation records. Detection may be off, "
                       "or no alert was raised.</p>"]
    incidents = anomalies["incidents"]
    if not incidents:
        html.append("<p>No alerts were recorded.</p>")
    # Investigations hold captured detail, so show them before isolated spikes.
    for item in sorted(incidents, key=lambda item: item["id"] is None)[:_SHOWN]:
        html.extend(_render_incident(item, attempt))
    if len(incidents) > _SHOWN:
        html.append(f"<p>{len(incidents) - _SHOWN} more incidents are in report.json.</p>")

    suppressed = [
        (rank, "unknown" if counts is None else ", ".join(f"{k} {n}" for k, n in counts.items()))
        for rank, counts in anomalies["suppressed"].items() if counts != {}
    ]
    if suppressed:
        html += ["<h3>Suppressed alerts</h3>", _table(("Rank", "Alerts by reason"), suppressed)]

    if anomalies["evaluations"]:
        html.append("<h3>Evaluations</h3><p>Ranges cover all recorded ranks. "
                    "Uneven batch and sample counts are normal.</p>")
        rows = []
        for item in anomalies["evaluations"]:
            ranks = item["ranks"].values()
            problems = [f"rank {rank} {row['status']}" for rank, row in item["ranks"].items()
                        if row["status"] != "finished"]
            problems += [f"rank {rank} has no record" for rank in item["unrecorded"]]
            rows.append((
                f"{item['phase']} {item['evaluation']}", item["iteration"],
                _span(row["batches"] for row in ranks), _span(row["samples"] for row in ranks),
                _span((row["data_wait_ns"] for row in ranks), _ms),
                _span((row["elapsed_ns"] for row in ranks), _ms),
                _span((sum(row["finalize_ns"].values()) for row in ranks
                       if row["status"] == "finished"), _ms),
                ", ".join(problems) or "finished",
            ))
        html.append(_table(("Evaluation", "Iteration", "Batches", "Samples", "Loader wait ms",
                            "Local shard ms", "Metric finalization ms", "Status"), rows))
        if anomalies["omitted_evaluations"]:
            html.append(f"<p>{anomalies['omitted_evaluations']} earlier evaluations omitted.</p>")
    html.extend(f"<p>{escape(note)}</p>" for note in anomalies["coverage"])
    return html


def _render_incident(item: dict[str, Any], attempt: Path) -> list[str]:
    """Show one alert, its captured batches, the follow-up and related ranks."""
    alert = item["alert"]
    title = [f"Rank {item['rank']}"]
    if item["id"] is not None:
        title.append(f"investigation {item['id']}")
    if alert is None:
        title.append("opening record missing")
    else:
        place = f"{alert['kind']} at {alert['phase']} iteration {alert['iteration']}"
        if item["evaluation"] is not None:
            place += f" in evaluation {item['evaluation']}"
        title.append(f"{place}, batch {alert['batch']}")
    if item["id"] is not None:
        title.append(item["status"] + (f" ({item['reason']})" if item["reason"] else ""))
    html = [f"<details><summary>{escape(' · '.join(title))}</summary>"]
    if alert is not None:
        html.append(
            f"<p>Observed {_ms(alert['observed_ns'])} ms against a reference of "
            f"{_ms(alert['reference_ns'])} ms, with a slow limit of {_ms(alert['limit_ns'])} ms. "
            f"{alert['slow']} of the last {alert['eligible']} judged batches were slow. Their "
            f"excess was {alert['lost']:.1%} of the total time.</p>"
        )
    html.append(_table(
        ("Batches", "Recorded", "Comparable", "Slow", "Median ms", "Median loader wait ms"),
        [
            (label, row["recorded"], row["comparable"], row["slow"],
             _ms(row["median_wall_ns"]), _ms(row["median_data_wait_ns"]))
            for label, row in (("Up to the alert", item["before"]), ("Follow-up", item["after"]))
            if row is not None
        ],
    ))

    notes = []
    if item["id"] is not None:
        if item["attempts"] is None:
            notes.append("No capture was recorded, so the watched range is unknown.")
        else:
            notes.append(f"Watched {item['attempts']} batches and " + (
                "captured a match." if item["found"] else "found no complete match."))
        if item["after"] is None:
            notes.append("No follow-up was recorded.")
    if item["unmatched_cuda"]:
        notes.append(f"{item['unmatched_cuda']} late CUDA results have no captured batch.")
    if item["steps"]:
        columns = [
            {**step, **step.get("detail", {}), **(step.get("detail", {}).get("cuda") or {})}
            for step in item["steps"]
        ]
        names = ["Captured batch"]
        for step in columns:
            slow = alert is not None and step["wall_ns"] > alert["limit_ns"]
            names.append(f"iteration {step['iteration']}, batch {step['batch']}"
                         + (" (slow)" if slow else ""))
        html.append(_table(names, [
            (label, *(
                "—" if (value := step.get(key)) is None else _ms(value) if key.endswith("_ns")
                else f"{value:.3f}" if key.endswith("_ms") else value for step in columns
            ))
            for label, key in _MEASURES if any(step.get(key) is not None for step in columns)
        ]))

    if item["possible_interference"] is None:
        notes.append("Overlap with watched batches on other ranks is unknown.")
    elif item["possible_interference"]:
        peers = ", ".join(
            f"rank {peer['rank']} investigation {peer['id']}"
            + ("" if peer["end_known"] else " (end unknown)")
            for peer in item["possible_interference"]
        )
        notes.append(f"Possible interference from detail collection on {peers}.")
    if item["also_alerted"]:
        ranks = ", ".join(map(str, item["also_alerted"]))
        notes.append(f"Other ranks with alerts at the same location: {ranks}.")
    html.extend(f"<p>{escape(note)}</p>" for note in notes)
    if item.get("collectives"):
        html.append(_table(("Collective at the alert iteration", "Match", "Host ms across ranks",
                            "Ranks without a record"), [
            (f"{call['group']} #{call['group_seq']} {call['operation'] or ''} · {call['site'] or ''}",
             call["status"], _span(call["duration_ns"].values(), _ms)
             + (" (submission only)" if call["submission_only"] else ""),
             ", ".join(map(str, call["unrecorded"])) or "—")
            for call in item["collectives"]
        ]))

    advice = item["suggestion"]
    if advice["measurement"] is None:
        lines = [f"No measurement suggested ({advice['reason']}). {advice['message']}"]
    else:
        source = advice["source"]
        slow = " and ".join(f"iteration {row['iteration']}, batch {row['batch']}"
                            for row in source["slow"])
        normal = "the reference time" if source["normal"] is None else (
            f"iteration {source['normal']['iteration']}, batch {source['normal']['batch']}")
        lines = [
            f"Suggested next measurement ({advice['measurement']}, "
            f"{advice['confidence']} confidence): {advice['message']}",
            f"Based on {slow}, compared with {normal}. This part can explain "
            f"{source['share']:.0%} of the added time.",
            *advice["limitations"],
        ]
    html.extend(f"<p>{escape(line)}</p>" for line in lines)
    records = ", ".join(map(str, item["records"])) or "unknown"
    html.append(f'<p>Full rows: <a href="timeline.json">timeline.json</a>, rank {item["rank"]}, '
                f"seq {escape(records)}.")
    graph = f"ranks/rank_{item['rank']}/execution_graph.html"
    if (attempt / graph).is_file():
        html.append(f' Sampled steps: <a href="{graph}">rank {item["rank"]} execution graph</a>.')
    html.append("</p></details>")
    return html


def _table(names: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    """Build a table in which every cell is escaped."""
    lines = [("th", names), *(("td", row) for row in rows)]
    return "<table>" + "".join(
        "<tr>" + "".join(f"<{tag}>{escape(str(value))}</{tag}>" for value in row) + "</tr>"
        for tag, row in lines
    ) + "</table>"


def _ms(value: int | None) -> str:
    return "—" if value is None else f"{value / 1e6:.3f}"


def _span(values: Iterable[int | None], show: Callable[[int], str] = str) -> str:
    """Show the smallest and largest known values across ranks."""
    known = [value for value in values if value is not None]
    if not known:
        return "—"
    low, high = show(min(known)), show(max(known))
    return low if low == high else f"{low} to {high}"
