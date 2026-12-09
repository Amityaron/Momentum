"""Validated runtime configuration, local market clocks and training windows."""
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

from production.data_reader import normalize_security
from production.security_identity import normalize_identity, source_security, artifact_key
from production.event_features import EXPORT_COLUMNS, TIME_COLUMNS
from production.mysql_connection import load_mysql_settings, quote_identifier
from production.rf_dataset import RFSettings
from production.realtime.price_features import PRICE_FEATURES

ROOT = Path(__file__).resolve().parents[2]
FEATURE_POLICY = "available_prefix_v1"


def resolve(path) -> Path:
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


@dataclass(frozen=True)
class Source:
    table: str
    security_column: str
    security_format: str
    time_column: str
    id_column: str
    aliases: dict

    def __post_init__(self):
        for value in (self.table, self.security_column, self.time_column, self.id_column, *self.aliases.keys(), *self.aliases.values()):
            quote_identifier(value)
        if self.security_format not in ("padded", "unpadded"):
            raise ValueError("Source security_format must be padded or unpadded")

    def source_security(self, security):
        numeric = source_security(security)
        return numeric if self.security_format == "padded" else str(int(numeric))


class RuntimeConfig:
    def __init__(self, path: Path):
        self.path = resolve(path)
        self.raw = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        self._configure()

    @classmethod
    def from_mapping(cls, values, path):
        """Validate an in-memory configuration without creating adapter files."""
        from copy import deepcopy
        instance = cls.__new__(cls)
        instance.path = resolve(path)
        instance.raw = deepcopy(values)
        instance._configure()
        return instance

    def _configure(self):
        self.security = normalize_identity(self.raw["security"])
        self.source_security = normalize_security(self.raw.get("source_security", source_security(self.security)))
        if self.source_security != source_security(self.security):
            raise ValueError("Variant and source_security must refer to the same numeric security")
        self.artifact_key = artifact_key(self.security)
        if self.raw.get("outlier_metadata_storage", "columns") not in {"columns", "state"}:
            raise ValueError("outlier_metadata_storage must be state or columns")
        if self.raw.get("state_backend", "sql") not in {"sql", "excel"}:
            raise ValueError("state_backend must be sql or excel")
        if self.raw.get("state_backend") == "excel":
            if self.raw.get("outlier_metadata_storage") != "state" or Path(self.raw.get("state_file", "")).suffix.lower() != ".xlsx":
                raise ValueError("Excel state requires existing-column mode and an xlsx state_file")
        self.db = load_mysql_settings(resolve(self.raw["db_config"]))
        self.tables = self.raw["tables"]
        expected_tables = {"outliers", "predictions"} if self.raw.get("state_backend") == "excel" else {"outliers", "predictions", "state"}
        if set(self.tables) != expected_tables:
            raise ValueError(f"Runtime tables must define {sorted(expected_tables)}")
        if self.tables["outliers"] != self.db.table:
            raise ValueError("Runtime and MySQL configuration must use the same Outliers table")
        for value in self.tables.values():
            quote_identifier(value)
        if len(set(self.tables.values())) != len(expected_tables):
            raise ValueError("Runtime tables must be distinct")
        self.sources = {kind: Source(**self.raw["sources"][kind]) for kind in ("books", "deals")}
        if set(self.tables.values()) & {source.table for source in self.sources.values()}:
            raise ValueError("Source tables cannot also be output tables")
        self.schedule = self.raw["schedule"]
        self.zone = ZoneInfo(self.schedule["timezone"])
        for name in ("open", "close", "friday_close"):
            time.fromisoformat(self.schedule[name])
        if not time.fromisoformat(self.schedule["open"]) < min(time.fromisoformat(self.schedule[name]) for name in ("close", "friday_close")):
            raise ValueError("Market opening must precede closing")
        for name in ("poll_seconds", "history_days", "max_source_rows", "settle_seconds", "training_years", "min_training_rows"):
            if type(self.raw[name]) is not int or self.raw[name] < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.schedule["close_delay_minutes"]) is not int or self.schedule["close_delay_minutes"] < 0:
            raise ValueError("Close delay must be a nonnegative integer")
        self.calculations = self.raw.get("calculations")
        if self.calculations is None:
            self.calculations = yaml.safe_load(resolve(self.raw["calculation_config"]).read_text(encoding="utf-8"))
        values = dict(self.raw["rf"])
        values["features"] = tuple(values["features"])
        if isinstance(values.get("class_weight"), dict):
            values["class_weight"] = {int(k): v for k, v in values["class_weight"].items()}
        self.rf = RFSettings(**values)
        delay = self.raw.get("prediction_delay_minutes", 0)
        if type(delay) is not int or delay < 0:
            raise ValueError("prediction_delay_minutes must be a nonnegative integer")
        if 'prediction_sql_flag' in self.raw:
            flag = self.raw['prediction_sql_flag']
            if type(flag) is not int or flag not in (0,1):
                raise ValueError('no_2_minutes must be 0 or 1')
            if flag == 1 and delay != 0:
                raise ValueError('no_2_minutes=1 requires prediction_delay_minutes=0')
        self.feature_policy = "available_prefix_prices_v1" if PRICE_FEATURES.intersection(self.rf.features) else FEATURE_POLICY
        if self.rf.target not in {"Y_hat_at_p_t_plus_2", "Y_hat"}:
            raise ValueError("SQL runtime target must be Y_hat_at_p_t_plus_2 or Y_hat")
        if (self.rf.forward_minutes, self.rf.target_tolerance_minutes) != (2, 1):
            raise ValueError("The current target contract is event_start+2 with one-minute forward tolerance")
        unsupported = set(TIME_COLUMNS) | {"security_key", "target_date", "event_id", "event_relation", "move_outlier_reason_first", "stage_dummy_signal_first", "Y_agg", "Y_hat"}
        supported = {name for name in EXPORT_COLUMNS if name not in unsupported and not name.startswith(("p_t_", "pct_change_"))}
        supported |= PRICE_FEATURES
        if set(self.rf.features) - supported:
            raise ValueError("Selected features are not available in intraminute event aggregates")

    def table(self, name):
        return f"{quote_identifier(self.db.database)}.{quote_identifier(self.tables[name])}"

    def now(self):
        return datetime.now(self.zone).replace(tzinfo=None)

    def trading_date(self, day):
        return day.weekday() in range(5) and str(day) not in self.schedule["excluded_dates"]

    def close_time(self, day):
        clock = self.schedule["friday_close"] if day.weekday() == 4 else self.schedule["close"]
        return datetime.combine(day, time.fromisoformat(clock))

    def during_market(self, now):
        opening = datetime.combine(now.date(), time.fromisoformat(self.schedule["open"]))
        return self.trading_date(now.date()) and opening <= now <= self.close_time(now.date())

    def can_close(self, day, now):
        return self.trading_date(day) and now >= self.close_time(day) + timedelta(minutes=self.schedule["close_delay_minutes"])

    def source_history_start(self, day):
        """Retain calendar-day behavior for the legacy runtime configuration."""
        return datetime.combine(day - timedelta(days=self.raw["history_days"]), time.min)

    def training_window(self, day):
        end = pd.Timestamp(day) + pd.Timedelta(days=1)
        start = end - pd.DateOffset(years=self.raw["training_years"])
        return start.date(), end.date()
