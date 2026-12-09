"""CSV-primary Books union and SQL-only Deals, with row-level conflict reports."""
from datetime import timedelta
from pathlib import Path
from time import monotonic

import pandas as pd

from production.data_reader import BOOK_NUMERIC, _validate
from production.database.readers import read_pair

BOOK_FIELDS = ["created_at", *BOOK_NUMERIC, "trading_phase", "security_status"]


def merge_rows(primary, supplement, *, reject_conflicts=True):
    """Unify by normalized source ID, including missing rows within partial dates."""
    if primary.empty:
        return supplement.copy(), []
    if supplement.empty:
        return primary.copy(), []
    columns = [name for name in BOOK_FIELDS if name in primary and name in supplement]
    left = primary.set_index("source_id_key", drop=False)
    right = supplement.set_index("source_id_key", drop=False)
    if left.index.has_duplicates or right.index.has_duplicates:
        raise ValueError("Source IDs must be unique before merging")
    shared = left.index.intersection(right.index)
    same = left.loc[shared, columns].eq(right.loc[shared, columns])
    same |= left.loc[shared, columns].isna() & right.loc[shared, columns].isna()
    conflicts = same.index[~same.all(axis=1)].tolist()
    if conflicts and reject_conflicts:
        raise ValueError(f"SOURCE_CONFLICT: {len(conflicts)} Book IDs differ, sample={conflicts[:10]}")
    merged = pd.concat([primary, supplement.loc[~supplement["source_id_key"].isin(left.index)]], ignore_index=True)
    return merged.sort_values("created_at", kind="stable").reset_index(drop=True), conflicts


def read_csv_books(config, start, end, emit):
    result = pd.DataFrame()
    for path in config.csv_paths:
        if path.stat().st_size == 0:
            emit("SOURCE_GAP", "Empty Books CSV, SQL supplementation remains enabled", path=str(path), level="WARNING")
            continue
        for raw in pd.read_csv(path, dtype="string", keep_default_na=False, chunksize=50000, encoding="utf-8-sig"):
            required = {"id", "security_number", config.csv_time, *BOOK_NUMERIC, "trading_phase", "security_status"}
            if missing := required - set(raw):
                raise ValueError(f"Books CSV lacks {sorted(missing)}: {path}")
            clock = pd.to_datetime(raw[config.csv_time], format="mixed", errors="raise")
            if clock.dt.tz is not None:
                raise ValueError("CSV timestamps must be naive local market time")
            mask = clock.ge(pd.Timestamp(start)) & clock.lt(pd.Timestamp(end))
            selected = raw.loc[mask].copy()
            if selected.empty:
                continue
            selected["created_at"] = raw.loc[mask, config.csv_time]
            # Exact duplicate export rows are harmless, different content is rejected.
            selected = selected.drop_duplicates().reset_index(drop=True)
            selected = _validate(selected, Path(path), "security_number", BOOK_NUMERIC)
            if not selected["security_key"].eq(getattr(config, "source_security", config.security)).all():
                raise ValueError(f"Books CSV contains another security: {path}")
            result, _ = merge_rows(result, selected)
    return result


def snapshot_identity(frame):
    """Match exact business snapshots when source databases use unrelated IDs.

    Several valid depth updates can share time and turnover. Keep those distinct.
    Only identical snapshots are unified across the two databases.
    """
    from production.database.repositories import payload_hash
    if frame.empty:
        return frame.copy()
    result = frame.copy()
    result["original_source_id"] = result.get("original_source_id", result["source_id_key"])
    numeric = [name for name in BOOK_NUMERIC if name in result]
    fields = ["security_key", "created_at", *numeric,
              *(name for name in ("trading_phase", "security_status") if name in result)]
    identity = result[fields].copy()
    for name in numeric:
        identity[name] = identity[name].astype(float)
    result["source_id_key"] = [str(int(payload_hash(list(row)),16)) for row in identity.itertuples(index=False,name=None)]
    return result.drop_duplicates("source_id_key",keep="first").reset_index(drop=True)


class HistoryReader:
    def __init__(self, connection, config, emit):
        self.connection, self.config, self.emit = connection, config, emit

    def read(self, start, end):
        books = read_csv_books(self.config, start, end, self.emit)
        if self.config.book_identity == "snapshot":
            books = snapshot_identity(books)
        book_parts, deal_parts = [], []
        day = pd.Timestamp(start)
        coverage = []
        conflicts = []
        while day < pd.Timestamp(end):
            following = min(day + pd.Timedelta(days=1), pd.Timestamp(end))
            try:
                pair = read_pair(self.connection, self.config, day.to_pydatetime(), following.to_pydatetime())
            except Exception as exc:
                self.emit("DB_READ_FAILED", "Historical source read failed", level="ERROR", date=str(day.date()))
                raise
            if self.config.book_identity == "snapshot":
                pair["books"] = snapshot_identity(pair["books"])
            csv_day = books.loc[books["created_at"].ge(day) & books["created_at"].lt(following)] if not books.empty else books
            merged, differing = merge_rows(csv_day, pair["books"], reject_conflicts=False)
            conflicts.extend(differing)
            if differing:
                self.emit("SOURCE_CONFLICT", "CSV retained, conflicting Book IDs block training", level="ERROR", day=str(day.date()), ids=differing[:20], count=len(differing))
            book_parts.append(merged)
            deal_parts.append(pair["deals"])
            expected = self.config.historical_date(day.date())
            row = dict(date=str(day.date()), expected=expected, csv_books=len(csv_day), sql_books=len(pair["books"]),
                       books=len(merged), deals=len(pair["deals"]), conflicts=len(differing))
            coverage.append(row)
            if expected and (merged.empty or pair["deals"].empty):
                self.emit("SOURCE_GAP", "Expected date lacks Books or Deals", level="WARNING", **row)
            self.emit("SOURCE_DAY_READ", "Historical source date read", **row)
            day = following
        result = {"books": pd.concat(book_parts, ignore_index=True), "deals": pd.concat(deal_parts, ignore_index=True)}
        for kind, frame in result.items():
            if not frame.empty and frame["source_id_key"].duplicated().any():
                raise ValueError(f"Source ID occurs on multiple dates in {kind}")
        return result, pd.DataFrame(coverage), conflicts


class SnapshotCache:
    """Overlap rescans plus periodic full reconciliation for arbitrary late inserts."""
    def __init__(self, emit=None):
        self.emit = emit or (lambda *args, **kwargs: None)
        self.snapshot_mode = False
        self.frames, self.end, self.refreshed = None, None, None
        self.last_query = None
        self.warm_books = None

    def read(self, connection, config, start, end):
        tick = monotonic()
        full = self.frames is None or end < self.end or tick - self.refreshed >= config.refresh_seconds
        lower = start if full else max(start, self.end - timedelta(seconds=config.overlap_seconds))
        try:
            fresh = read_pair(connection, config, lower, end)
        except Exception as exc:
            raise RuntimeError(f"DB_READ_FAILED: {exc}") from exc
        if full and hasattr(config, "csv_paths"):
            books = fresh["books"]
            cutoff = pd.Timestamp(end).normalize()
            session = config.calculations["trading_session"]
            if not books.empty:
                eligible = books.loc[books["created_at"].lt(cutoff) & books["trading_phase"].eq(session["book_phase"]) & books["security_status"].eq(session["book_status"])]
                available_dates = eligible["created_at"].dt.normalize().nunique()
            else:
                available_dates = 0
            stage = config.calculations["stage"]
            required_dates = 1 if stage.get("history_mode") == "rolling_trading" else stage["historical_days"]
            if available_dates < required_dates:
                if self.warm_books is None:
                    self.warm_books = read_csv_books(config, start, cutoff, self.emit)
                if not self.warm_books.empty:
                    warm = self.warm_books.loc[self.warm_books["created_at"].ge(pd.Timestamp(start))]
                    if config.book_identity == "snapshot":
                        self.snapshot_mode = True
                        warm, books = snapshot_identity(warm), snapshot_identity(books)
                    books, _ = merge_rows(warm, books)
                    fresh["books"] = books
                    self.warm_books = warm
        if self.snapshot_mode:
            fresh["books"] = snapshot_identity(fresh["books"])
        if full:
            updated = fresh
        else:
            updated = {}
            for kind, frame in fresh.items():
                previous = self.frames[kind]
                if previous.empty:
                    updated[kind] = frame
                    continue
                # The overlap is replaced, never appended blindly.
                retained = previous.loc[previous["created_at"].lt(lower) & previous["created_at"].ge(start)]
                if frame.empty:
                    updated[kind] = retained.reset_index(drop=True)
                    continue
                if retained.empty:
                    updated[kind] = frame.reset_index(drop=True)
                    continue
                combined = pd.concat([retained, frame], ignore_index=True)
                updated[kind] = combined.drop_duplicates("source_id_key", keep="last").sort_values("created_at", kind="stable").reset_index(drop=True)
        self.frames, self.end = updated, end
        if full:
            self.refreshed = tick
        self.last_query = dict(full_refresh=full, start=str(lower), end=str(end), read_rows={k:len(v) for k,v in fresh.items()})
        return updated
