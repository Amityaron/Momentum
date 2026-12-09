"""One stock list, explicit per-stock parameters and explicit historical training windows."""
from copy import deepcopy
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from production.data_reader import normalize_security
from production.security_identity import normalize_identity, source_security, artifact_key
from production.runtime.config import RuntimeConfig
from production.calculation_settings import book_settings
from production.calculation_settings import minute_settings
from production.trend_windows import LabelSettings
from production.realtime.processor import outlier_settings

ROOT = Path(__file__).resolve().parents[2]


def engine_hashes():
    import hashlib
    names = ["book_stage.py", "minute_features.py", "stage_matcher.py", "generate_y.py", "label_tail.py", "trend_windows.py", "outliers.py", "event_features.py", "realtime/processor.py", "realtime/price_features.py", "rolling_stage.py", "stage_clock.py", "calculation_settings.py"]
    return {name: hashlib.sha256((ROOT / "production" / name).read_bytes()).hexdigest() for name in names}


def known_keys(mapping, allowed, name):
    if not isinstance(mapping, dict):
        raise ValueError(f"{name} must be a mapping")
    if unknown := set(mapping) - set(allowed):
        raise ValueError(f"Unknown {name} fields: {sorted(unknown)}")


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def training_window(training):
    """Convert inclusive configured dates into a half-open processing interval."""
    explicit = "start_date" in training or "end_date" in training
    if explicit:
        if "calendar_year" in training:
            raise ValueError("Use start_date/end_date or calendar_year, not both")
        if "start_date" not in training or "end_date" not in training:
            raise ValueError("Both training.start_date and training.end_date are required")
        try:
            start = date.fromisoformat(str(training["start_date"]))
            last = date.fromisoformat(str(training["end_date"]))
            end = last + timedelta(days=1)
        except (ValueError, OverflowError) as exc:
            raise ValueError("Training dates must be valid ISO dates (YYYY-MM-DD)") from exc
        if start > last:
            raise ValueError("Training start_date must not follow end_date")
        return start, end
    year = positive(training.get("calendar_year"), "calendar_year")
    if year < 2000 or year > 9998:
        raise ValueError("calendar_year must be between 2000 and 9998")
    return date(year, 1, 1), date(year + 1, 1, 1)


class StockConfig(RuntimeConfig):
    def training_window(self, day=None):
        return training_window(self.resolved_training(self.now()))

    def resolved_training(self, now):
        if self.training.get("end_date") != "latest_closed":
            return self.training
        return dict(self.training, end_date=self.latest_closed_day(now).isoformat())

    def latest_closed_day(self, now):
        day = now.date()
        for _ in range(370):
            if self.can_close(day, now):
                return day
            day -= timedelta(days=1)
        raise ValueError("No closed trading day found")

    def historical_date(self, day):
        """Preserve historical weekday changes instead of applying today's session."""
        session = self.calculations["trading_session"]
        if day < date.fromisoformat(str(session["rule_change_date"])):
            allowed = session["before_weekdays"]
        else:
            allowed = [*session["after_weekdays"],4]
        return day.weekday() in allowed and str(day) not in self.schedule["excluded_dates"]

    def source_history_start(self, day):
        """Include the configured number of previous scheduled trading dates."""
        remaining = self.raw["history_days"]
        candidate = day
        for _ in range(remaining * 370):
            candidate -= timedelta(days=1)
            if self.historical_date(candidate):
                remaining -= 1
                if remaining == 0:
                    return datetime.combine(candidate, time.min)
        raise ValueError("Insufficient scheduled trading dates for source history")

    def label_days(self, now):
        first = self.training.get("override_label_start")
        last = self.training.get("override_label_end")
        if first:
            day, end = date.fromisoformat(str(first)), date.fromisoformat(str(last))
            if day > end:
                raise ValueError("Label range starts after its end")
            days = []
            while day <= end:
                if self.trading_date(day):
                    if not self.can_close(day, now):
                        raise ValueError("Requested label date has not closed")
                    days.append(day)
                day += timedelta(days=1)
            return days
        return [self.latest_closed_day(now)]


class SystemConfig:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.raw = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        if not isinstance(self.raw, dict) or self.raw.get("version") != 1:
            raise ValueError("system.yaml requires version: 1")
        root = Path(self.raw.get("root", str(ROOT)))
        known_keys(self.raw, {"version","root","db_config","service","paths","tables","securities","prediction_jobs_table"}, "system")
        self.root = root.resolve() if root.is_absolute() else (self.path.parent / root).resolve()
        from production.mysql_connection import quote_identifier
        self.prediction_jobs_table = self.raw.get("prediction_jobs_table", "momentum_prediction_jobs")
        quote_identifier(self.prediction_jobs_table)
        self.service = self.raw["service"]
        known_keys(self.service, {"timezone","default_poll_seconds","max_workers","log_retention_days"}, "service")
        self.zone = ZoneInfo(self.service["timezone"])
        for name in ("max_workers", "default_poll_seconds", "log_retention_days"):
            positive(self.service[name], name)
        self.paths = {key: self.resolve(value) for key, value in self.raw["paths"].items()}
        self.stocks = []
        seen = set()
        for item in self.raw["securities"]:
            if not isinstance(item["security"], str):
                raise ValueError("security must be quoted text to preserve leading zeros in YAML")
            security = normalize_identity(item["security"])
            if security in seen:
                raise ValueError(f"Duplicate security {security}")
            seen.add(security)
            if type(item["enabled"]) is not bool:
                raise ValueError(f"{security}: enabled must be true or false")
            try:
                stock = self._stock(item, security)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{security}: {exc}") from exc
            stock.enabled = item["enabled"]
            self.stocks.append(stock)
        if not self.stocks:
            raise ValueError("At least one security is required")
        from momentum_common.event_sources import configure_event_sources
        configure_event_sources(self)

    def resolve(self, value):
        path = Path(value)
        return path.resolve() if path.is_absolute() else (self.root / path).resolve()

    def enabled(self):
        return [stock for stock in self.stocks if stock.enabled]

    def _stock(self, item, security):
        known_keys(item, {"security","source_security","enabled","initial_model","history_days","max_source_rows","overlap_seconds","full_refresh_seconds","trading","training","sources","features","rf","calculations"}, "security")
        known_keys(item["training"], {"calendar_year","start_date","end_date","mode","min_training_rows","warmup_days","allow_partial_history","override_label_start","override_label_end","allow_during_market"}, "training")
        known_keys(item["trading"], {"open","close","friday_close","close_delay_minutes","excluded_dates","poll_seconds","prediction_delay_minutes","no_2_minutes","allow_model_history_window_change","allow_model_open_time_change"}, "trading")
        permission = item["trading"].get("allow_model_history_window_change", False)
        if type(permission) is not bool:
            raise ValueError("trading.allow_model_history_window_change must be true or false")
        open_permission = item["trading"].get("allow_model_open_time_change", False)
        if type(open_permission) is not bool:
            raise ValueError("trading.allow_model_open_time_change must be true or false")
        training = deepcopy(item["training"])
        training.setdefault("allow_during_market", False)
        if type(training["allow_during_market"]) is not bool:
            raise ValueError("training.allow_during_market must be true or false")
        if training.get("end_date") == "latest_closed":
            if training.get("mode") != "sql":
                raise ValueError("training.end_date latest_closed requires mode sql")
        else:
            training_window(training)
        if training.get("mode") not in {"auto", "bootstrap", "daily", "sql"}:
            raise ValueError("training.mode must be auto, bootstrap, daily or sql")
        if type(training.get("allow_partial_history")) is not bool:
            raise ValueError("allow_partial_history must be true or false")
        if bool(training.get("override_label_start")) != bool(training.get("override_label_end")):
            raise ValueError("Both override label dates are required")
        sources = deepcopy(item["sources"])
        if sources["deals"].pop("source") != "sql":
            raise ValueError("Deals must come from SQL only")
        books = sources["books"]
        csv_paths = [self.resolve(value) for value in books.pop("csv_files")]
        for path in csv_paths:
            if not path.is_file():
                raise ValueError(f"Books CSV does not exist: {path}")
        csv_time = books.pop("csv_time_column")
        book_identity = books.pop("identity_mode")
        if book_identity not in {"source_id", "snapshot"}:
            raise ValueError("Books identity_mode must be source_id or snapshot")
        timestamp_verified = books.pop("timestamp_verified")
        if type(timestamp_verified) is not bool:
            raise ValueError("timestamp_verified must be true or false")
        fill_sql = books.pop("fill_missing_from_sql")
        if fill_sql is not True:
            raise ValueError("Books SQL supplementation must be enabled")
        rf = deepcopy(item["rf"])
        rf["features"] = item["features"]
        runtime = dict(security=security, source_security=item.get("source_security", source_security(security)), db_config=str(self.resolve(self.raw["db_config"])),
                       model_root=str(self.paths["models"]), initial_model=item.get("initial_model"),
                       tables=deepcopy(self.raw["tables"]), sources=sources,
                       schedule={**item["trading"], "timezone": self.service["timezone"]},
                       poll_seconds=item["trading"].get("poll_seconds", self.service["default_poll_seconds"]),
                       allow_model_history_window_change=permission,
                       allow_model_open_time_change=open_permission,
                       history_days=item["history_days"], max_source_rows=item["max_source_rows"],
                       settle_seconds=120, training_years=1, min_training_rows=training["min_training_rows"],
                       rf=rf, prediction_delay_minutes=item["trading"].get("prediction_delay_minutes", 2), outlier_metadata_storage="state", state_backend="excel",
                       state_file=str(self.paths["runtime_state"] / f"{artifact_key(security)}.xlsx"),
                       calculations=deepcopy(item["calculations"]))
        runtime["schedule"].pop("poll_seconds", None)
        runtime["schedule"].pop("prediction_delay_minutes", None)
        runtime["schedule"].pop("no_2_minutes", None)
        if 'no_2_minutes' in item['trading']:
            runtime['prediction_sql_flag'] = item['trading']['no_2_minutes']
        runtime["schedule"].pop("allow_model_history_window_change", None)
        runtime["schedule"].pop("allow_model_open_time_change", None)
        runtime["schedule"]["excluded_dates"] = [date.fromisoformat(str(day)).isoformat() for day in runtime["schedule"]["excluded_dates"]]
        if runtime["initial_model"]:
            runtime["initial_model"] = str(self.resolve(runtime["initial_model"]))
        from production.database.repositories import payload_hash
        components = {"calculations": runtime["calculations"], "schedule": runtime["schedule"], "sources": runtime["sources"], "csv_time_column": csv_time, "book_identity": book_identity, "history_days": runtime["history_days"], "engine": engine_hashes()}
        runtime["calculation_contract"] = payload_hash(components)
        runtime["active_model_file"] = str(self.paths["models"] / artifact_key(security) / "active_model.json")
        runtime["prediction_jobs_table"] = self.prediction_jobs_table
        runtime["live_sql_jobs"] = True
        stock = StockConfig.from_mapping(runtime, self.path)
        stock.calculation_contract_components = components
        stock.training = training
        stock.training_window()
        stock.training_cache = self.paths["training_cache"] / artifact_key(security)
        stock.csv_paths, stock.csv_time = csv_paths, csv_time
        stock.book_identity, stock.timestamp_verified = book_identity, timestamp_verified
        stock.overlap_seconds = positive(item["overlap_seconds"], "overlap_seconds")
        stock.refresh_seconds = positive(item["full_refresh_seconds"], "full_refresh_seconds")
        stock.warmup_days = positive(training["warmup_days"], "warmup_days")
        if training.get("override_label_start"):
            first = date.fromisoformat(str(training["override_label_start"]))
            last = date.fromisoformat(str(training["override_label_end"]))
            if first > last:
                raise ValueError("Label range starts after its end")
        book_settings(stock.calculations, stock.schedule)
        minute_settings(stock.calculations)
        LabelSettings(**stock.calculations["offline_y"])
        outlier_settings(stock)
        return stock
