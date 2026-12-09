"""Historical Deal/Book matching, selected Stage sequences, and clipped durations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

STAGE_COLUMNS = ["stage", "Stage_time_A", "Stage_time_B", "Stage_time_W", "dummy_A", "dummy_B", "dummy_W"]
DebugSink = Callable[[str, pd.DataFrame], None]


@dataclass(frozen=True)
class MatcherSettings:
    match_by_security: bool = False
    filter_ready: bool = False
    look_forward_last_deal: bool = True

    def __post_init__(self) -> None:
        if self.match_by_security is not False or self.filter_ready is not False or self.look_forward_last_deal is not True:
            raise ValueError("Only the approved legacy matching policies are implemented")


def volume_keys(values: pd.Series) -> pd.Series:
    """Preserve legacy nearest-integer pandas rounding, including half-way ties."""
    numeric = pd.to_numeric(values, errors="raise")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all() or numeric.lt(0).any():
        raise ValueError("Matching volume keys must be finite and nonnegative")
    return numeric.round(0).astype("Int64").astype(str)


def _validate_times(frame: pd.DataFrame, required: set[str], name: str) -> None:
    if missing := required - set(frame):
        raise ValueError(f"Missing {name} columns: {sorted(missing)}")
    values = frame["created_at"]
    if not pd.api.types.is_datetime64_dtype(values) or values.isna().any():
        raise ValueError(f"{name} timestamps must be valid and timezone-naive")


def prepare_stage_books(books: pd.DataFrame) -> pd.DataFrame:
    """Validate an explicit Stage artifact and assign legacy local row identity.

    Invalid artifacts fail rather than silently losing records. Valid stage
    spelling is normalized as in the original. Readiness never removes a row.
    """
    _validate_times(books, {"created_at", "total_volume", "stage", "source_id_key", "security_key", "stage_ready"}, "Stage Book")
    if books["source_id_key"].isna().any() or books.duplicated(["security_key", "source_id_key"]).any():
        raise ValueError("Stage Book source IDs must be present and unique per security")
    if books["security_key"].isna().any() or not books["security_key"].astype("string").str.fullmatch(r"\d{8}").all():
        raise ValueError("Stage Book securities must be normalized")
    result = books.copy()
    result["stage"] = result["stage"].astype("string").str.strip().str.upper()
    if not result["stage"].isin(["W", "B", "A", "N"]).all():
        raise ValueError("Stage Book contains missing or invalid Stage labels")
    if not result["stage_ready"].isin([True, False]).all() or result["stage_ready"].isna().any():
        raise ValueError("stage_ready must contain explicit boolean values")
    result["_volume_key"] = volume_keys(result["total_volume"])
    result["target_date"] = result["created_at"].dt.normalize()
    result = result.sort_values(["target_date", "created_at"]).reset_index(drop=True)
    result["_stage_row_id"] = np.arange(len(result))
    return result


def stage_time_seconds(times: np.ndarray, stages: np.ndarray, minute_start: pd.Timestamp) -> dict:
    """Extend each selected Book until the next selected Book, then clip."""
    totals = {f"Stage_time_{letter}": 0.0 for letter in "ABW"}
    start = minute_start.value
    end = (minute_start + pd.Timedelta(minutes=1)).value
    for position, (timestamp, stage) in enumerate(zip(times, stages)):
        if stage not in "ABW":
            continue
        next_time = int(times[position + 1]) if position + 1 < len(times) else end
        duration = pd.Timedelta(min(next_time, end) - max(int(timestamp), start)).total_seconds()
        if duration > 0:
            totals[f"Stage_time_{stage}"] += duration
    total = sum(totals.values())
    if total > 60:
        totals = {key: value * (60 / total) for key, value in totals.items()}
    return {key: round(float(value), 6) for key, value in totals.items()}


def _match_minute(group: pd.DataFrame, books: pd.DataFrame, lookup: dict, security: str) -> tuple[dict, dict]:
    ordered = group.sort_values("created_at")
    minute = ordered["created_at"].min().floor("min")
    times = books["created_at"].to_numpy(dtype="datetime64[ns]").view("i8")
    parts = []
    matched = ambiguous = links = 0
    for key in ordered["_volume_key"]:
        indices = lookup.get(key)
        if indices is None:
            continue
        matched += 1
        ambiguous += int(len(indices) > 1)
        links += len(indices)
        parts.append(indices)
    direct = np.unique(np.concatenate(parts)) if parts else np.array([], dtype=int)
    # Legacy groupby(["target_date"]) stores tuple keys, but context lookup uses
    # scalar dates. Its context branches are unreachable in the reference path.
    # Preserve the observed behavior rather than silently repairing the lookup.
    selected = np.unique(np.concatenate(parts)) if parts else direct
    selected = selected[np.lexsort((books["_stage_row_id"].to_numpy()[selected], times[selected]))]
    stages = books["stage"].to_numpy()[selected]
    sequence = "".join(stages)
    features = {"stage": sequence, **stage_time_seconds(times[selected], stages, minute), **{f"dummy_{letter}": int(letter in sequence) for letter in "ABW"}}
    chosen = books.iloc[selected]
    audit = {
        "security_key": security, "created_at": minute, "deal_rows": len(ordered),
        "matched_deals": matched, "unmatched_deals": len(ordered) - matched,
        "ambiguous_deals": ambiguous, "matching_row_links": links,
        "direct_unique_books": len(direct), "context_only_books": len(selected) - len(direct),
        "selected_books": len(selected), "selected_unready_books": int((~chosen["stage_ready"].astype(bool)).sum()),
        "legacy_context_lookup_active": False,
        "cross_security_selected_books": int(chosen["security_key"].ne(security).sum()),
        "selected_after_minute_end": int(chosen["created_at"].ge(minute + pd.Timedelta(minutes=1)).sum()),
        "latest_selected_book_time": chosen["created_at"].max(),
        "earliest_selected_book_time": chosen["created_at"].min(),
    }
    return features, audit


def calculate_stage_features(eligible_deals: pd.DataFrame, stage_books: pd.DataFrame, settings: MatcherSettings | None = None, debug_sink: DebugSink | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match already session-filtered Deals and return features plus minute audit.

    Matching deliberately ignores Book security and readiness, and includes all
    same-date volume matches. Empty Books yield explicit unmatched diagnostics.
    """
    settings = settings or MatcherSettings()
    _validate_times(eligible_deals, {"created_at", "turnover", "security_key", "source_id_key"}, "Deal")
    if eligible_deals.empty:
        raise ValueError("No eligible Deals supplied for Stage matching")
    if eligible_deals["security_key"].isna().any() or eligible_deals["security_key"].nunique() != 1 or not eligible_deals["security_key"].astype("string").str.fullmatch(r"\d{8}").all():
        raise ValueError("Deals must contain exactly one normalized security")
    if eligible_deals["source_id_key"].isna().any() or eligible_deals["source_id_key"].duplicated().any():
        raise ValueError("Deal source IDs must be present and unique")
    if not eligible_deals["created_at"].is_monotonic_increasing:
        raise ValueError("Eligible Deals must be chronological")
    books = prepare_stage_books(stage_books)
    deals = eligible_deals.copy()
    deals["_volume_key"] = volume_keys(deals["turnover"])
    deals["target_date"] = deals["created_at"].dt.normalize()
    security = str(deals["security_key"].iloc[0])
    day_books = {day: group.reset_index(drop=True) for day, group in books.groupby("target_date", sort=False)}
    features, audits = [], []
    for day, group in deals.groupby("target_date", sort=True):
        book_day = day_books.get(day, books.iloc[:0]).copy()
        # The legacy lookup applies another timestamp sort before context use.
        book_day = book_day.sort_values("created_at").reset_index(drop=True)
        lookup = book_day.groupby("_volume_key", sort=False).indices
        for minute, minute_deals in group.groupby(group["created_at"].dt.floor("min"), sort=True):
            values, audit = _match_minute(minute_deals, book_day, lookup, security)
            features.append({"created_at": minute, "security_key": security, **values})
            audits.append(audit)
    result = pd.DataFrame(features).set_index("created_at")
    diagnostics = pd.DataFrame(audits)
    result.attrs["stage_matcher"] = {"eligible_deals": len(deals), "stage_book_rows": len(books), "output_minutes": len(result), "minutes_with_stage": int(result["stage"].ne("").sum()), "matched_deals": int(diagnostics["matched_deals"].sum()), "unmatched_deals": int(diagnostics["unmatched_deals"].sum()), "ambiguous_deals": int(diagnostics["ambiguous_deals"].sum()), "minutes_with_future_books": int(diagnostics["selected_after_minute_end"].gt(0).sum()), "minutes_selecting_unready_books": int(diagnostics["selected_unready_books"].gt(0).sum()), "cross_security_selected_books": int(diagnostics["cross_security_selected_books"].sum()), "live_ready": False}
    if debug_sink is not None:
        debug_sink("prepared_stage_books", books)
        debug_sink("minute_match_audit", diagnostics.copy())
        debug_sink("minute_stage_features", result.reset_index())
    return result, diagnostics


def join_stage_features(minutes: pd.DataFrame, stages: pd.DataFrame) -> pd.DataFrame:
    """Join on security and minute without changing numerical minute features."""
    if any(column in minutes for column in STAGE_COLUMNS):
        raise ValueError("Minute input already contains Stage features")
    left, right = minutes.reset_index(), stages.reset_index()
    keys = ["security_key", "created_at"]
    joined = left.merge(right, on=keys, how="left", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Some minute bars have no Stage matching result")
    return joined.drop(columns="_merge").set_index("created_at")
