"""Local runtime acceptance checks. No connection to the user's SQL server."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import date, datetime, timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from production.database.repositories import clean, encode, sql_scalar
from production.model_registry import ModelRegistry
from production.runtime.config import ROOT, RuntimeConfig, Source
from production.services.labels import attach_targets
from production.services.training import train_from_sql, training_events


@pytest.fixture
def runtime_config(tmp_path):
    raw = yaml.safe_load((ROOT / "tests/fixtures/config/runtime00662577.yaml").read_text())
    database_config = tmp_path / "mysql.yaml"
    database_config.write_text(yaml.safe_dump({"host": "localhost", "user": "test", "database": "bulldog", "table": "momentum_outliers", "password_env": "MOMENTUM_TEST_PASSWORD"}))
    raw["db_config"] = str(database_config)
    raw["model_root"] = str(tmp_path / "models")
    raw["initial_model"] = None
    raw["rf"]["n_estimators"] = 7
    raw["rf"]["n_jobs"] = 1
    raw["min_training_rows"] = 4
    source = tmp_path / "runtime.yaml"
    source.write_text(yaml.safe_dump(raw))
    config = RuntimeConfig(source)
    config.now = lambda: datetime.min
    return config


class DummyConnection:
    def rollback(self):
        pass


class MemoryRepository:
    def __init__(self, frame=None):
        self.frame = frame if frame is not None else pd.DataFrame()
        self.states = {}
        self.labels = []
        self.connection = DummyConnection()
        self.saved_events = {}
        self.predictions = []

    def prime_live(self, config, now):
        from production.realtime.live_events import TRACKING_SLOT, select_live_events
        self._live_tracking_session = "test-live-session"
        selection = select_live_events(None, [], config, now, now, self._live_tracking_session)
        self.states[TRACKING_SLOT] = selection.state

    def events(self, start, end):
        if self.frame.empty:
            return self.frame.copy()
        dates = pd.to_datetime(self.frame["target_date"])
        return self.frame.loc[dates.ge(pd.Timestamp(start)) & dates.lt(pd.Timestamp(end))].copy()

    def get_state(self, slot):
        return self.states.get(slot)

    def put_state(self, slot, value, now):
        self.states[slot] = deepcopy(value)

    def update_labels(self, rows, now):
        self.labels.extend(deepcopy(rows))

    @contextmanager
    def transaction(self):
        before = deepcopy((self.states, self.labels, self.saved_events, self.predictions))
        try:
            yield
        except BaseException:
            self.states, self.labels, self.saved_events, self.predictions = before
            raise

    @contextmanager
    def lock(self, purpose):
        yield

    def save_event(self, event, now, policy):
        identity = event["event_id"]
        previous = self.saved_events.get(identity)
        changed = previous is None or previous[1] != event
        revision = 1 if previous is None else previous[0] + int(changed)
        self.saved_events[identity] = (revision, deepcopy(event))
        features = {key: event.get(key) for key in ("diff1", "vwap_slope1", "Stage_time_B", "dummy_A")}
        return revision, changed, features

    def has_prediction(self, event):
        key = (pd.Timestamp(event["target_date"]).date(), event.get("security_key"))
        return any(row[0] == event["event_id"] and row[4:] == key for row in self.predictions)

    def save_prediction(self, event, revision, features, predicted, metadata, now, policy):
        if self.has_prediction(event):
            return False
        self.predictions.append((event["event_id"], revision, metadata["model_id"], dict(predicted), pd.Timestamp(event["target_date"]).date(), event.get("security_key")))
        return True

    def cancel_missing(self, day, identities):
        return 0


def labelled_events(config):
    dates = pd.to_datetime(["2026-10-20"] * 6 + ["2026-10-21"] * 6)
    frame = pd.DataFrame({"security_key": config.security, "target_date": dates, "event_start": dates + pd.Timedelta(hours=11), "event_id": list(range(1, 7)) * 2, "Y_hat_at_p_t_plus_2": [-2, 0, 2] * 4, "event_status": "HISTORICAL", "feature_values_json": None, "feature_policy": "legacy_full_dataset"})
    for index, feature in enumerate(config.rf.features):
        frame[feature] = np.arange(12, dtype=float) + index
    return frame


@pytest.mark.parametrize("value,expected", [("2026-10-29T17:20:00", True), ("2026-10-29T17:20:01", False), ("2026-10-30T14:59:59", True), ("2026-10-30T15:00:01", False), ("2026-11-01T12:00:00", False), ("2026-10-31T12:00:00", False)])
def test_market_schedule(runtime_config, value, expected):
    assert runtime_config.during_market(datetime.fromisoformat(value)) is expected


def test_close_delay_and_annual_window(runtime_config):
    assert not runtime_config.can_close(date(2026, 10, 29), datetime(2026, 10, 29, 17, 34, 59))
    assert runtime_config.can_close(date(2026, 10, 29), datetime(2026, 10, 29, 17, 35))
    assert runtime_config.can_close(date(2026, 10, 30), datetime(2026, 10, 30, 15, 15))
    assert runtime_config.training_window(date(2026, 10, 29)) == (date(2025, 10, 30), date(2026, 10, 30))


def test_source_identifier_format_and_identifier_safety():
    source = Source("books", "security_number", "unpadded", "update_time", "id", {})
    assert source.source_security("00662577") == "662577"
    with pytest.raises(ValueError):
        Source("books;drop", "security", "padded", "time", "id", {})


def test_unsupported_live_feature_fails_before_sql(runtime_config):
    values = runtime_config.raw
    values["rf"]["features"] = ["p_t_plus_2_price_1m"]
    runtime_config.path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="not available"):
        RuntimeConfig(runtime_config.path)


def test_null_zero_boolean_and_timestamp_encoding():
    assert json.loads(encode({"zero": 0, "nan": np.nan, "flag": np.bool_(True), "nat": pd.NaT})) == {"zero": 0, "nan": None, "flag": True, "nat": None}
    assert sql_scalar(pd.NaT) is None and sql_scalar(np.nan) is None
    assert sql_scalar(pd.Timestamp("2026-10-29 12:00:00")) == datetime(2026, 10, 29, 12)


def test_targets_forward_lookup_and_mapping(runtime_config):
    minutes = pd.DataFrame({"Y": [1, -2, 2], "price_1m": [100, 101, 102]}, index=pd.to_datetime(["2026-10-29 10:30", "2026-10-29 10:33", "2026-10-29 10:35"]))
    events = pd.DataFrame({"event_start": pd.to_datetime(["2026-10-29 10:30", "2026-10-29 10:33", "2026-10-29 17:20"]), "event_end": pd.to_datetime(["2026-10-29 10:30", "2026-10-29 10:33", "2026-10-29 17:20"]), "event_id": [1, 2, 3], "event_status": "PRELIMINARY"})
    rows = attach_targets(events, minutes, runtime_config.rf)
    assert [row["target"] for row in rows] == [-2, 2, None]
    assert rows[0]["actual"] == datetime(2026, 10, 29, 10, 33)
    assert rows[0]["Y_hat"] == 0 and rows[2]["status"] == "MISSING_TARGET"


def test_forward_target_never_crosses_date_and_preserves_historical_aggregate(runtime_config):
    minutes = pd.DataFrame({"Y": [2], "price_1m": [100]}, index=pd.to_datetime(["2026-10-30 00:00"]))
    events = pd.DataFrame({"event_start": pd.to_datetime(["2026-10-29 23:58"]), "event_end": pd.to_datetime(["2026-10-29 23:58"]), "event_id": [1], "Y_agg": [99], "event_status": ["HISTORICAL"]})
    row = attach_targets(events, minutes, runtime_config.rf)[0]
    assert row["target"] is None and row["Y"] == 99 and row["Y_hat"] == 99


def test_sql_training_uses_saved_feature_values_and_excludes_invalid_targets(runtime_config):
    frame = labelled_events(runtime_config)
    frame.loc[0, "feature_values_json"] = json.dumps({key: 777 for key in runtime_config.rf.features})
    frame.loc[1, "Y_hat_at_p_t_plus_2"] = np.nan
    frame.loc[2, "Y_hat_at_p_t_plus_2"] = 99
    frame.loc[3, "event_status"] = "CANCELLED"
    accepted, rejected = training_events(frame, runtime_config)
    assert len(accepted) == 9 and len(rejected) == 2
    assert accepted.loc[accepted["event_id"].eq(1)].iloc[0]["diff1"] == 777


def test_real_annual_sql_training_saves_reloadable_bundle_and_activates(runtime_config, monkeypatch):
    repository = MemoryRepository(labelled_events(runtime_config))
    monkeypatch.setattr("production.database.readers.read_pair", lambda *args: pytest.fail("RF trains only from SQL Outliers"))
    result = train_from_sql(repository, runtime_config, date(2026, 10, 29), datetime(2026, 10, 29, 18))
    assert result["source"] == "MYSQL_OUTLIERS" and result["training_rows"] == 12
    assert result["window_start"] == "2025-10-30" and result["reload_exact"]
    assert repository.states["active_model"]["model_id"] == result["model_id"]
    assert (Path(result["model_path"]).parent / "reports/confusion_matrix_counts.csv").is_file()
    assert ModelRegistry(repository, runtime_config).active()[1]["model_id"] == result["model_id"]


def test_failed_model_verification_retains_previous_active_model(runtime_config, monkeypatch):
    repository = MemoryRepository(labelled_events(runtime_config))
    repository.states["active_model"] = {"path": "previous", "model_id": "previous"}
    def fail(*args):
        raise ValueError("Simulated reload failure")
    monkeypatch.setattr("production.services.training.load_model", fail)
    with pytest.raises(ValueError, match="reload failure"):
        train_from_sql(repository, runtime_config, date(2026, 10, 29), datetime(2026, 10, 29, 18))
    assert repository.states["active_model"]["model_id"] == "previous"


def test_live_cycle_restarts_without_duplicate_prediction(runtime_config, monkeypatch):
    from production.services.live import live_cycle
    repository = MemoryRepository()
    repository.prime_live(runtime_config, datetime(2026,10,29,10,59))
    frame = pd.DataFrame({"source_id_key": ["1"]})
    monkeypatch.setattr("production.services.live.read_pair", lambda *args: {"books": frame, "deals": frame})
    event = {"event_id": 1000660, "target_date": pd.Timestamp("2026-10-29"), "event_start": pd.Timestamp("2026-10-29 11:00"), "event_status": "CONFIRMED", "event_volume_time": pd.Timestamp("2026-10-29 11:00"), "event_confirm_time": pd.Timestamp("2026-10-29 10:59"), **{key: 1.0 for key in runtime_config.rf.features}}
    monkeypatch.setattr("production.services.live.process_snapshot", lambda *args: (frame, [event]))
    monkeypatch.setattr("production.services.live.predict_rf", lambda *args: pd.DataFrame({"RF_prediction": [2], "RF_probability_-2": [0.1], "RF_probability_0": [0.2], "RF_probability_2": [0.7]}))
    class Registry:
        def active(self):
            return object(), {"model_id": "test"}, runtime_config.rf
    first = live_cycle(repository, runtime_config, datetime(2026, 10, 29, 11), Registry())
    second = live_cycle(repository, runtime_config, datetime(2026, 10, 29, 11, 0, 30), Registry())
    assert first["predictions"] == 1 and second["predictions"] == 0
    event["diff1"] = -4.0
    third = live_cycle(repository, runtime_config, datetime(2026, 10, 29, 11, 1), Registry())
    assert third["predictions"] == 0 and len(repository.predictions) == 1
    assert repository.saved_events[event["event_id"]][1]["diff1"] == 1.0
    assert third["changed"] == 0


def test_live_outside_market_never_reads_source(runtime_config, monkeypatch):
    from production.services.live import live_cycle
    monkeypatch.setattr("production.services.live.read_pair", lambda *args: pytest.fail("No Sunday reads"))
    assert live_cycle(MemoryRepository(), runtime_config, datetime(2026, 11, 1, 12))["status"] == "OUTSIDE_SESSION"




def test_partial_stage_durations_stop_at_current_second():
    from production.realtime.processor import partial_stage_durations
    minute = pd.Timestamp("2026-10-29 11:00")
    books = pd.DataFrame({"created_at": pd.to_datetime(["2026-10-29 11:00:05", "2026-10-29 11:00:20"]), "total_volume": [100, 200], "stage": ["B", "A"], "source_id_key": ["1", "2"], "security_key": "00662577", "stage_ready": True})
    deals = pd.DataFrame({"created_at": pd.to_datetime(["2026-10-29 11:00:06", "2026-10-29 11:00:21"]), "turnover": [100, 200]})
    values = partial_stage_durations(deals, books, minute, minute + pd.Timedelta(seconds=30))
    assert values == {"Stage_time_A": 10.0, "Stage_time_B": 15.0, "Stage_time_W": 0.0}




def test_provisional_volume_event_does_not_wait_for_movement(runtime_config):
    from production.realtime.processor import provisional_events
    index = pd.date_range("2026-10-29 10:20", periods=101, freq="min")
    frame = pd.DataFrame({"security_key": "00662577", "qty_sum": [10] * 100 + [1000], "price_1m": 100.0, "diff": 0.0, "z_score": 0.0, "vwap_slope_1m": 0.0}, index=index)
    # Remove movement by making historical lower/upper thresholds straddle zero.
    frame["diff"] = np.tile([-1.0, 1.0], 51)[:101]
    frame["vwap_slope_1m"] = frame["diff"]
    frame.loc[index[-4:], ["diff", "vwap_slope_1m"]] = 0.0
    events = provisional_events(frame, runtime_config, index[-1] + pd.Timedelta(seconds=10))
    event = next(row for row in events if row["event_volume_time"] == index[-1])
    assert event["event_status"] == "PRELIMINARY"
    assert event["event_id"] == 1000000 + index[-1].hour * 60 + index[-1].minute
    assert all(name in event for name in runtime_config.rf.features)


def test_model_activation_rejects_automatic_cutoff_downgrade(runtime_config):
    repository = MemoryRepository(labelled_events(runtime_config))
    newer = train_from_sql(repository, runtime_config, date(2026, 10, 29), datetime(2026, 10, 29, 18))
    older = train_from_sql(repository, runtime_config, date(2026, 10, 28), datetime(2026, 10, 29, 18), activate=False)
    registry = ModelRegistry(repository, runtime_config)
    with pytest.raises(ValueError, match="newer training window"):
        registry.activate(older["model_path"], datetime(2026, 10, 29, 19))
    assert repository.states["active_model"]["model_id"] == newer["model_id"]
    registry.activate(older["model_path"], datetime(2026, 10, 29, 19), allow_older=True)
    assert repository.states["active_model"]["model_id"] == older["model_id"]






def test_live_rejects_a_model_trained_in_the_future(runtime_config, monkeypatch):
    from production.services.live import live_cycle
    frame = pd.DataFrame({"source_id_key": ["1"]})
    monkeypatch.setattr("production.services.live.read_pair", lambda *args: {"books": frame, "deals": frame})
    monkeypatch.setattr("production.services.live.process_snapshot", lambda *args: pytest.fail("No future-trained predictions"))
    class Registry:
        def active(self):
            return object(), {"provenance": {"window_end_exclusive": "2026-10-31"}}, runtime_config.rf
    with pytest.raises(ValueError, match="trained before"):
        live_cycle(MemoryRepository(), runtime_config, datetime(2026, 10, 29, 12), Registry())
