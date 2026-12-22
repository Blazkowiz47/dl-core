"""Choose the next measurement from an incident's captured batches.

Input and output are plain dictionaries. Nothing is measured, run or changed here.
"""

from __future__ import annotations

from math import isfinite
from typing import Any

_ENOUGH = 0.5  # A cause must explain at least half of the added time.
_CLEAR = 0.8
_STAGES = {
    "loader": ("data_wait_ns", "lookahead_wait_ns"),
    "preprocessing": ("preprocess_ns",),
    "transfer": ("to_device_ns",),
}
# These overlap the stages, so their shares are not added to them.
_OVERLAPPING = {
    "garbage_collection": ("gc_ns",), "cpu": ("thread_cpu_ns",), "device": ("cuda_ns",),
}
_MEASUREMENTS = {
    "loader": {
        "message": "Time the data loader alone, without the model, over enough batches to "
                   "include several slow ones. If the pauses remain, look inside loading. "
                   "Otherwise compare two short runs that differ only in num_workers.",
        "limitation": "Activity inside loader workers is not recorded.",
    },
    "preprocessing": {
        "message": "Time preprocess_batch alone on the same batches, several times each. This "
                   "shows whether certain batches are slow or the delay moves between them.",
        "limitation": "This is host time and can include waiting for earlier GPU work.",
    },
    "transfer": {
        "message": "Time the device transfer alone. On a GPU, synchronize before and after each "
                   "copy. Then change only pin_memory and repeat.",
        "limitation": "This is host time and can include waiting for earlier GPU work.",
    },
    "garbage_collection": {
        "message": "In a short run, log the generation and duration of every collection with "
                   "gc.callbacks. Check whether the slow batches match full collections.",
        "limitation": "Collections are timed for the whole process, not only the training thread.",
    },
    "device": {
        "message": "Record a few steps around a slow batch with torch.profiler, including CUDA "
                   "activity. Check whether kernels take longer or the GPU is idle between them.",
        "limitation": "CUDA times are intervals and can include idle gaps.",
    },
    "cpu": {
        "message": "Record the CPU activity of several steps, including a slow one, with "
                   "torch.profiler. Compare which operations take longer.",
        "limitation": "The training thread can also use CPU time while it waits for a GPU.",
    },
    "waiting": {
        "message": "Find out what the training thread waits for. On a GPU, first repeat the run "
                   "with diagnostics.profile.cuda: true if CUDA times are missing. Then record "
                   "several steps with torch.profiler and look for collectives and device "
                   "synchronization.",
        "limitation": "The evidence does not show what the thread waited for.",
    },
}
_ABSTAINED = {
    "insufficient": "There are no two captured batches that differ enough to compare.",
    "interrupted": "The investigation or the recording of a rank did not finish.",
    "missing_records": "Ranks or records are missing, so other causes may be hidden.",
    "suppressed": "Other alerts on this rank were counted without evidence. The captured "
                  "batches may not represent them.",
    "interference": "Another rank was, or may have been, collecting detail while this evidence "
                    "was recorded.",
    "unclear": "The recorded stages do not show where most of the added time went.",
    "malformed": "The evidence has missing or invalid values.",
}


def suggest_measurement(incident: dict[str, Any], anomalies: dict[str, Any]) -> dict[str, Any]:
    """Suggest what to measure next for one incident, or say why the evidence is too weak.

    ``anomalies`` is that section of ``report.json`` and ``incident`` one of its rows.
    Neither is changed. The result always has the same keys. Without a suggestion,
    ``measurement`` is None and ``reason`` holds a short code.
    """
    try:
        reason = _blocker(incident, anomalies)
        return _abstain(reason) if reason else _compare(incident)
    except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError):
        return _abstain("malformed")


def _abstain(reason: str) -> dict[str, Any]:
    return {
        "measurement": None, "reason": reason, "message": _ABSTAINED[reason],
        "confidence": None, "source": None, "limitations": [],
    }


def _blocker(incident: dict[str, Any], anomalies: dict[str, Any]) -> str | None:
    """Return why the evidence cannot be trusted, before looking at any timing."""
    if incident["id"] is None:
        return "insufficient"  # A spike saves no detail.
    if incident["status"] != "closed":
        return "interrupted"
    if anomalies["uncertain_ranks"] or incident["alert"] is None:
        return "missing_records"
    # Only an orderly exit writes these counts. A rank without them, including a peer,
    # may have raised alerts or collected detail that was never recorded.
    suppressed, rank = anomalies["suppressed"], str(incident["rank"])
    if rank not in suppressed or not all(isinstance(row, dict) for row in suppressed.values()):
        return "interrupted"
    if suppressed[rank]:
        return "suppressed"
    if incident["possible_interference"] != []:
        return "interference"  # None means that the overlap is unknown.
    return None if incident["found"] else "insufficient"


def _compare(incident: dict[str, Any]) -> dict[str, Any]:
    """Find the recorded part that explains most of the added time."""
    alert = incident["alert"]
    steps = []
    for step in incident["steps"]:
        step = {**step, **step["detail"]}
        cuda = step.get("cuda")
        if cuda is not None and cuda["status"] == "ready":
            step["cuda_ns"] = cuda["work_ms"] * 1e6
        steps.append(step)
    if len(steps) != 2:
        return _abstain("insufficient")  # The first watched batch was already slow.

    drift = alert["kind"] == "drift"
    if drift:
        # Drift captures no normal batch. Zeros give the most that loading or garbage
        # collection can explain. Other stages have no known baseline.
        normal = {"wall_ns": alert["reference_ns"], "data_wait_ns": 0,
                  "lookahead_wait_ns": 0, "gc_ns": 0}
        pairs = [(step, normal) for step in steps]
    else:
        normal, slow = steps
        if alert["kind"] != "repeated" or not (
            normal["wall_ns"] <= alert["limit_ns"] < slow["wall_ns"]
        ):
            raise ValueError("The captured batches do not match the alert")
        pairs = [(slow, normal)]
    added = min(_number(slow["wall_ns"]) - _number(normal["wall_ns"]) for slow, _ in pairs)
    if added < 0.2 * normal["wall_ns"]:
        return _abstain("insufficient")

    shares = {name: _share(pairs, keys) for name, keys in (_STAGES | _OVERLAPPING).items()}
    stages = [shares[name] for name in _STAGES]
    shares["step"] = None if None in stages else 1 - sum(stages)
    known = {name: share for name, share in shares.items() if share is not None}
    largest = max((name for name in (*_STAGES, "step") if name in known),
                  key=known.__getitem__, default=None)
    if known.get("garbage_collection", 0) >= _ENOUGH:
        measurement = "garbage_collection"
        share = known[measurement]
    elif largest is None or known[largest] < _ENOUGH:
        return _abstain("unclear")
    elif largest != "step":
        measurement, share = largest, known[largest]
    elif known.get("device", 0) >= _ENOUGH:
        measurement, share = "device", min(known["step"], known["device"])
    elif "cpu" not in known:
        return _abstain("unclear")
    elif known["cpu"] >= _ENOUGH:
        measurement, share = "cpu", min(known["step"], known["cpu"])
    else:
        measurement, share = "waiting", min(known["step"], 1 - known["cpu"])

    # One captured occurrence never justifies high confidence. Without CUDA times,
    # CPU work and waiting cannot be told apart from waiting for the GPU.
    clear = (
        share >= _CLEAR and not drift and not incident["also_alerted"]
        and (measurement not in ("cpu", "waiting") or "device" in known)
    )
    limitations = [
        "No normal batch was captured, so the usual time of this part is unknown. The share "
        "is the most that it can explain." if drift else
        "Only one slow batch was compared with one normal batch. Others may differ.",
        _MEASUREMENTS[measurement]["limitation"],
    ]
    if incident["also_alerted"]:
        limitations.append("Other ranks raised alerts at the same location, so the slowdown "
                           "may have started there.")
    return {
        "measurement": measurement, "reason": None,
        "message": _MEASUREMENTS[measurement]["message"],
        "confidence": "medium" if clear else "low",
        "source": {
            "rank": incident["rank"], "incident": incident["id"], "alert": alert["kind"],
            "phase": alert["phase"], "slow": [_place(slow) for slow, _ in pairs],
            "normal": None if drift else _place(normal), "added_ns": added,
            "share": round(min(share, 1), 3),
            "shares": {name: round(value, 3) for name, value in known.items()},
            "records": list(incident["records"]),
        },
        "limitations": limitations,
    }


def _place(step: dict[str, Any]) -> dict[str, Any]:
    return {"iteration": step["iteration"], "batch": step["batch"]}


def _share(pairs: list[tuple[dict, dict]], keys: tuple[str, ...]) -> float | None:
    """Return the part of the added time in these fields, or None if any is unknown."""
    shares = []
    for slow, normal in pairs:
        after = [_number(slow.get(key)) for key in keys]
        before = [_number(normal.get(key)) for key in keys]
        if None in after or None in before:
            return None
        shares.append((sum(after) - sum(before)) / (slow["wall_ns"] - normal["wall_ns"]))
    return min(shares)


def _number(value: Any) -> int | float | None:
    """Accept a finite duration or None. Reports can be damaged or edited by hand."""
    if value is None:
        return None
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"Invalid duration: {value!r}")
    return value
