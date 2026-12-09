"""Pipeline input provenance and explicit date coverage, without feature formulas."""
import json
from pathlib import Path

import pandas as pd

from production.data_reader import CsvDataReader
from production.minute_features import filter_trading_hours
from tests.reference_tools.run_book_stage import settings_from_config as book_settings
from tests.reference_tools.run_minute_features import ROOT, _path, settings_from_config as minute_settings
from tests.reference_tools.run_stage_matcher import file_sha256, load_stage_artifact


def fingerprint(path: Path, *, content: bool = False) -> dict:
    stat = path.stat()
    result = {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if content:
        result["sha256"] = file_sha256(path)
    return result


def verify_fingerprints(values: list[dict]) -> None:
    for expected in values:
        actual = fingerprint(Path(expected["path"]), content="sha256" in expected)
        if actual != expected:
            raise ValueError(f"Pipeline input changed: {expected['path']}")


def load_upstream(path: Path, module: str, security: str) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["security"] != security or manifest["math_sha256"] != file_sha256(ROOT / f"production/{module}.py"):
        raise ValueError(f"Reused {module} artifact has incompatible security or mathematics")
    output = Path(manifest["output_path"])
    if "output_sha256" in manifest and manifest["output_sha256"] != file_sha256(output):
        raise ValueError(f"Reused {module} output hash differs from its manifest")
    manifest["manifest_path"] = str(path.resolve())
    return manifest


def coverage_table(deal_dates: pd.Series, book_dates: pd.Series, unready_dates: set, start: str | None, end: str | None) -> pd.DataFrame:
    deals = deal_dates.value_counts().sort_index()
    books = book_dates.value_counts()
    frame = pd.DataFrame({"target_date": deals.index, "eligible_deal_rows": deals.values})
    frame["requested"] = True
    if start is not None:
        frame["requested"] &= frame["target_date"].ge(pd.Timestamp(start))
    if end is not None:
        frame["requested"] &= frame["target_date"].le(pd.Timestamp(end))
    frame["eligible_book_rows"] = frame["target_date"].map(books).fillna(0).astype(int)
    frame["book_date_available"] = frame["eligible_book_rows"].gt(0)
    frame["incomplete_book_warmup"] = frame["target_date"].isin(unready_dates)
    frame["selected"] = frame["requested"] & frame["book_date_available"]
    return frame


def inspect_inputs(config: dict, security: str, *, stage_source: str, stage_book: Path | None, start: str | None, end: str | None, minute_run: dict | None = None) -> pd.DataFrame:
    reader = CsvDataReader(_path(config["paths"]["books"]), _path(config["paths"]["deals"]))
    deals = reader.read_deals(security)
    if minute_run is not None:
        expected = (minute_run["input_source_bytes"], minute_run["input_source_mtime_ns"])
        stat = Path(minute_run["input_path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != expected or Path(minute_run["input_path"]).resolve() != _path(config["paths"]["deals"]).resolve():
            raise ValueError("Reused minutes do not describe the configured unchanged Deals")
        if minute_run["requested_start"] is not None or minute_run["requested_end"] is not None:
            raise ValueError("Pipeline reuse requires minutes fitted on the full Deals input")
    deals = filter_trading_hours(deals.loc[deals["jumbo"].eq(0)], minute_settings(config))
    deal_dates = deals["created_at"].dt.normalize()
    if stage_book is not None:
        books = load_stage_artifact(stage_book)
        books = books.loc[books["security_key"].eq(security)]
        book_dates = books["created_at"].dt.normalize()
        unready = set(book_dates.loc[~books["stage_ready"]])
    else:
        books = reader.read_books(security)
        settings = book_settings(config)
        books = books.loc[books["trading_phase"].eq(settings.active_phase) & books["security_status"].eq(settings.active_status) & books["created_at"].dt.time.gt(pd.Timestamp(settings.book_after).time())]
        book_dates = books["created_at"].dt.normalize()
        unready = set(sorted(book_dates.unique())[:settings.history_days])
    return coverage_table(deal_dates, book_dates, unready, start, end)
