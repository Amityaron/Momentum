"""Validated CSV access without trading-session or feature calculations.

All source records are validated before security/date filtering. Source ID and
security columns retain their CSV spelling as strings. Added source_id_key and
security_key columns support exact, normalized joins without floating-point IDs.
"""
from __future__ import annotations

import csv
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Protocol
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
BOOK_NUMERIC = ("total_volume",) + tuple(
    f"{side}_{field}_{level}"
    for side in ("bid", "ask")
    for field in ("price", "quantity")
    for level in range(1, 6)
)
DEAL_NUMERIC = ("price", "qty", "turnover", "jumbo")
KEY_COLUMNS = ("source_id_key", "security_key")
ISSUE_COLUMNS = ("source_record", "id", "column", "value", "reason")
NAIVE_ISO = r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?"
TimeBound = str | pd.Timestamp | None


class DataValidationError(ValueError):
    """Invalid source records, with every detected issue available for reporting."""

    def __init__(self, path: Path, issues: pd.DataFrame):
        self.path = path
        self.issues = issues
        counts = issues.groupby(["column", "reason"]).size().to_dict()
        super().__init__(f"Invalid CSV {path}: {len(issues)} issues {counts}. Sample: {issues.head(5).to_dict('records')}")


class DataReader(Protocol):
    """Interface future data sources must satisfy without changing calculations."""

    def read_books(self, security: str, *, start: TimeBound = None, end: TimeBound = None) -> pd.DataFrame: ...

    def read_deals(self, security: str, *, start: TimeBound = None, end: TimeBound = None) -> pd.DataFrame: ...


def _integer_keys(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    text = values.astype("string").str.strip()
    valid = text.str.fullmatch(r"\+?\d+(?:\.0+)?").fillna(False)
    keys = text.str.replace(r"\.0+$", "", regex=True).str.lstrip("+0")
    valid &= keys.ne("").fillna(False)
    return keys.where(valid), valid


def normalize_security(security: str) -> str:
    """Normalize positive integer-like security IDs to eight decimal digits."""
    keys, valid = _integer_keys(pd.Series([security], dtype="string"))
    if not valid.iloc[0] or len(keys.iloc[0]) > 8:
        raise ValueError(f"Security must be a positive integer-like ID of at most eight digits: {security!r}")
    return keys.iloc[0].zfill(8)


def _bound(value: TimeBound, *, end: bool = False) -> pd.Timestamp | None:
    if value is None:
        return None
    try:
        timestamp = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid processing bound: {value!r}") from exc
    if pd.isna(timestamp) or timestamp.tzinfo is not None:
        raise ValueError(f"Processing bounds must be valid timezone-naive timestamps: {value!r}")
    if end and isinstance(value, str) and len(value) == 10:
        timestamp += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    return timestamp


def _read_csv(path: Path, security_column: str, required: tuple[str, ...]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required input CSV does not exist: {path}")
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            header = next(csv.reader(source), [])
        missing = sorted(set(required) - set(header))
        duplicate_headers = sorted({name for name in header if header.count(name) > 1})
        reserved = sorted(set(KEY_COLUMNS) & set(header))
        if missing or duplicate_headers or reserved:
            raise ValueError(f"Invalid schema in {path}: missing={missing}, duplicate_headers={duplicate_headers}, reserved_columns={reserved}")
        return pd.read_csv(path, encoding="utf-8-sig", dtype="string", keep_default_na=False, on_bad_lines="error")
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Cannot read input CSV {path}: {exc}") from exc


def _validate(frame: pd.DataFrame, path: Path, security_column: str, numeric: tuple[str, ...]) -> pd.DataFrame:
    issues: list[pd.DataFrame] = []

    def record(mask: pd.Series, column: str, reason: str) -> None:
        if mask.any():
            selected = frame.loc[mask]
            issues.append(pd.DataFrame({"source_record": selected.index + 1, "id": selected["id"], "column": column, "value": selected[column], "reason": reason}))

    ids, valid_ids = _integer_keys(frame["id"])
    securities, valid_securities = _integer_keys(frame[security_column])
    valid_securities &= securities.str.len().le(8).fillna(False)
    record(~valid_ids, "id", "invalid_positive_integer_identifier")
    record(~valid_securities, security_column, "invalid_security_identifier")
    duplicate_ids = ids.notna() & ids.duplicated(keep=False)
    record(duplicate_ids, "id", "duplicate_source_identifier")
    text_time = frame["created_at"].astype("string")
    timestamps = pd.to_datetime(text_time.where(text_time.str.fullmatch(NAIVE_ISO).fillna(False)), format="ISO8601", errors="coerce")
    record(timestamps.isna(), "created_at", "invalid_or_non_naive_timestamp")
    converted = {}
    for column in numeric:
        values = pd.to_numeric(frame[column], errors="coerce")
        finite = pd.Series(np.isfinite(values), index=frame.index).fillna(False)
        record(~finite, column, "missing_or_nonfinite_numeric")
        record(finite & values.lt(0), column, "negative_numeric")
        if "quantity" in column or column in ("qty", "total_volume", "jumbo"):
            record(finite & values.mod(1).ne(0), column, "nonintegral_quantity")
        converted[column] = values
    if issues:
        raise DataValidationError(path, pd.concat(issues, ignore_index=True)[list(ISSUE_COLUMNS)])
    result = frame.assign(**converted)
    result["created_at"] = timestamps.astype("datetime64[ns]")
    result["source_id_key"] = ids.astype("string")
    result["security_key"] = securities.str.zfill(8).astype("string")
    return result


@dataclass(frozen=True)
class CsvDataReader:
    """Read complete CSVs with strict validation and explicit inclusive bounds.

    Relative paths are resolved by the caller. Date-only end strings include
    the whole day. Timestamp end bounds are exact. No timezone is assumed.
    Duplicate IDs are errors across the complete file, including other securities.
    Debug exports use unique filenames, are bounded, and never modify input files.
    """

    books_path: Path
    deals_path: Path
    debug_dir: Path | None = None
    debug_max_rows: int = 10000

    def __post_init__(self) -> None:
        if not isinstance(self.debug_max_rows, int) or isinstance(self.debug_max_rows, bool) or self.debug_max_rows < 1:
            raise ValueError("debug_max_rows must be a positive integer")

    def read_books(self, security: str, *, start: TimeBound = None, end: TimeBound = None) -> pd.DataFrame:
        return self._read(Path(self.books_path), "books", "security_number", BOOK_NUMERIC, security, start, end)

    def read_deals(self, security: str, *, start: TimeBound = None, end: TimeBound = None) -> pd.DataFrame:
        return self._read(Path(self.deals_path), "deals", "security", DEAL_NUMERIC, security, start, end)

    def _read(self, path: Path, kind: str, security_column: str, numeric: tuple[str, ...], security: str, start: TimeBound, end: TimeBound) -> pd.DataFrame:
        key = normalize_security(security)
        lower, upper = _bound(start), _bound(end, end=True)
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"Processing start {lower} is after end {upper}")
        required = ("id", "created_at", security_column, *numeric)
        if kind == "books":
            required += ("trading_phase", "security_status")
        raw = _read_csv(path, security_column, required)
        data = _validate(raw, path, security_column, numeric)
        mask = data["security_key"].eq(key)
        if lower is not None:
            mask &= data["created_at"].ge(lower)
        if upper is not None:
            mask &= data["created_at"].le(upper)
        result = data.loc[mask].sort_values("created_at", kind="stable").reset_index(drop=True)
        result.attrs["reader"] = {"source": str(path), "kind": kind, "security": key, "input_rows": len(raw), "output_rows": len(result), "start": str(lower), "end": str(upper), "duplicate_identifiers": 0}
        if kind == "books":
            missing_categories = {column: int(raw[column].str.strip().eq("").sum()) for column in ("trading_phase", "security_status")}
            result.attrs["reader"]["missing_source_categories"] = missing_categories
            if any(missing_categories.values()):
                LOGGER.warning("Blank Book categories preserved for downstream eligibility filtering", extra={"module_name": __name__, **result.attrs["reader"]})
        if self.debug_dir is not None:
            directory = Path(self.debug_dir)
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / f"{kind}_{key}_{uuid4().hex}.csv"
            result.head(self.debug_max_rows).to_csv(destination, index=False, mode="x")
            result.attrs["reader"]["debug_path"] = str(destination)
            result.attrs["reader"]["debug_rows"] = min(len(result), self.debug_max_rows)
        LOGGER.info("CSV validation and filtering completed", extra={"module_name": __name__, **result.attrs["reader"]})
        return result


class _JsonFormatter(logging.Formatter):
    def __init__(self, run_id: str, security: str):
        super().__init__()
        self.run_id = run_id
        self.security = security

    def format(self, record: logging.LogRecord) -> str:
        fields = {name: getattr(record, name, None) for name in ("run_id", "security", "input_rows", "output_rows", "duration_seconds", "output_path", "validation_status", "missing_source_categories")}
        fields["run_id"] = fields["run_id"] or self.run_id
        fields["security"] = fields["security"] or self.security
        return json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(), "level": record.levelname, "module": record.name, "message": record.getMessage(), **fields})


def main(argv: list[str] | None = None) -> int:
    """Validate one raw file independently, without running later stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=("books", "deals"))
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--security", required=True)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--output", type=Path, help="Optional new CSV path, existing files are protected")
    parser.add_argument("--debug-dir", type=Path)
    parser.add_argument("--debug-max-rows", type=int, default=10000)
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    args = parser.parse_args(argv)
    run_id = uuid4().hex
    args.log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(args.log_dir / f"reader_{run_id}.jsonl", mode="x", encoding="utf-8")
    console_handler = logging.StreamHandler()
    handlers = (file_handler, console_handler)
    for handler in handlers:
        handler.setFormatter(_JsonFormatter(run_id, args.security))
        LOGGER.addHandler(handler)
    previous_level, previous_propagate = LOGGER.level, LOGGER.propagate
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    started = perf_counter()
    context = {"run_id": run_id, "security": args.security}
    LOGGER.info("Reader processing started", extra=context)
    try:
        reader = CsvDataReader(args.path, args.path, args.debug_dir, args.debug_max_rows)
        method = reader.read_books if args.kind == "books" else reader.read_deals
        result = method(args.security, start=args.start, end=args.end)
        if args.output is not None:
            result.to_csv(args.output, index=False, mode="x")
        LOGGER.info("Reader processing completed", extra={**context, "input_rows": result.attrs["reader"]["input_rows"], "output_rows": len(result), "duration_seconds": perf_counter() - started, "output_path": str(args.output) if args.output else None, "validation_status": "PASS"})
        return 0
    except (ValueError, OSError) as exc:
        LOGGER.error(str(exc), extra={**context, "duration_seconds": perf_counter() - started, "validation_status": "FAIL"})
        return 2
    finally:
        for handler in handlers:
            LOGGER.removeHandler(handler)
            handler.close()
        LOGGER.setLevel(previous_level)
        LOGGER.propagate = previous_propagate


if __name__ == "__main__":
    raise SystemExit(main())
