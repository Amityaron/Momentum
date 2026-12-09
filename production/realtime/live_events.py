"""Track live Volume candidates without replaying historical day events."""
from copy import deepcopy
from dataclasses import dataclass

import pandas as pd


TRACKING_SLOT = "live_event_tracking"


@dataclass
class EventSelection:
    state: dict
    events: list
    initialized: bool = False
    ignored_history: int = 0
    expired: int = 0
    newly_confirmed: int = 0


def _deadline(anchor, config):
    # Minute bars include the entire final confirmation minute.
    minutes = config.calculations["outliers"]["lookforward_minutes"]
    return anchor + pd.Timedelta(minutes=minutes + 1)


def _confirmed(event, anchor, config, asof):
    if event.get("event_status") != "CONFIRMED":
        return False
    confirmation = event.get("event_confirm_time")
    if confirmation is None or pd.isna(confirmation):
        return False
    confirmation = pd.Timestamp(confirmation)
    lower = anchor - pd.Timedelta(minutes=config.calculations["outliers"]["lookback_minutes"])
    upper = anchor + pd.Timedelta(minutes=config.calculations["outliers"]["lookforward_minutes"])
    return confirmation != anchor and lower <= confirmation <= min(upper, asof)


def select_live_events(previous, candidates, config, asof, observed_at, session):
    """Return a transactional plan. The caller persists it only with its SQL writes."""
    asof, observed_at = pd.Timestamp(asof), pd.Timestamp(observed_at)
    day = str(asof.date())
    by_id = {str(int(event["event_id"])): event for event in candidates}
    if not previous or previous.get("session") != session or previous.get("date") != day:
        waiting = {key: deepcopy(entry) for key, entry in (previous or {}).get("tracked", {}).items()
                   if (previous or {}).get("date") == day and entry.get("phase") == "WAITING_PREDICTION"}
        state = {"version": 2, "session": session, "date": day,
                 "watermark": observed_at.floor("min").isoformat(),
                 "seen": sorted(set(by_id) | set(waiting)), "tracked": waiting}
        return EventSelection(state, [deepcopy(entry["event"]) for entry in waiting.values()],
                              initialized=True, ignored_history=len(candidates))
    state = deepcopy(previous)
    selection = EventSelection(state, [])
    watermark = pd.Timestamp(state["watermark"])
    seen = set(state["seen"])
    for identity, event in by_id.items():
        if identity in seen:
            continue
        seen.add(identity)
        anchor = pd.Timestamp(event["event_volume_time"])
        if (anchor.date() != asof.date() or anchor < watermark or anchor > asof.floor("min")
                or observed_at >= _deadline(anchor, config)):
            selection.ignored_history += 1
            continue
        state["tracked"][identity] = {"phase": "OPEN", "volume_time": anchor.isoformat()}
    for identity, entry in state["tracked"].items():
        if entry["phase"] in {"PUBLISHED", "EXPIRED"}:
            continue
        if entry["phase"] == "WAITING_PREDICTION":
            selection.events.append(deepcopy(entry["event"]))
            continue
        anchor = pd.Timestamp(entry["volume_time"])
        if observed_at >= _deadline(anchor, config):
            entry["phase"] = "EXPIRED"
            entry.pop("event", None)
            selection.expired += 1
            continue
        current = by_id.get(identity)
        if entry["phase"] == "OPEN" and current and _confirmed(current, anchor, config, asof):
            entry.update(phase="CONFIRMED", event=deepcopy(current))
            selection.newly_confirmed += 1
        if entry["phase"] == "CONFIRMED":
            selection.events.append(deepcopy(entry["event"]))
    state["seen"] = sorted(seen)
    state["watermark"] = max(watermark, asof.floor("min")).isoformat()
    return selection


def mark_published(state, event):
    entry = state["tracked"][str(int(event["event_id"]))]
    entry["phase"] = "PUBLISHED"
    entry.pop("event", None)



def expire_before_publication(state, event, config, observed_at):
    """Recheck the same configured window after expensive work or SQL waits."""
    entry = state["tracked"][str(int(event["event_id"]))]
    if entry["phase"] == "WAITING_PREDICTION":
        return False
    if pd.Timestamp(observed_at) < _deadline(pd.Timestamp(entry["volume_time"]), config):
        return False
    entry["phase"] = "EXPIRED"
    entry.pop("event", None)
    return True
