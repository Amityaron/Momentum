"""Known price examples and readiness for immediate SQL signal publication."""
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from production.realtime.price_features import PRICE_FEATURES, add_price_features, prediction_ready
from production.runtime.config import ROOT, RuntimeConfig
from test_runtime import runtime_config


def config():
    settings = yaml.safe_load((ROOT / "tests/fixtures/config/settings.yaml").read_text())
    return SimpleNamespace(calculations=settings, rf=SimpleNamespace(features=tuple(sorted(PRICE_FEATURES))), raw={"prediction_delay_minutes": 0})


def event():
    time = pd.Timestamp("2026-11-05 11:00")
    return {"security_key": "00224014", "target_date": time.normalize(), "event_id": 1000660, "event_start": time, "event_end": time, "event_volume_time": time, "event_confirm_time": time, "event_status": "CONFIRMED"}


def minutes():
    return pd.DataFrame({"price_1m": [98., 100., 110.]}, index=pd.to_datetime(["2026-11-05 10:58", "2026-11-05 11:00", "2026-11-05 11:02"]))


def test_prices_match_known_percentage_changes():
    row = add_price_features([event()], minutes(), config(), "2026-11-05 11:02")[0]
    assert row["pct_change_p_t_plus_2_vs_p_t"] == pytest.approx(10.)
    assert row["pct_change_p_t_vs_p_t_minus_2"] == pytest.approx((100 / 98 - 1) * 100)
    assert row["pct_change_p_t_plus_2_vs_p_t_minus_2"] == pytest.approx((110 / 98 - 1) * 100)
    assert row["event_status"] == "CONFIRMED"
    assert prediction_ready(row, config(), "2026-11-05 11:02")


def test_missing_future_price_stays_pending_and_future_append_is_ignored():
    first = add_price_features([event()], minutes(), config(), "2026-11-05 11:00")[0]
    assert pd.isna(first["pct_change_p_t_plus_2_vs_p_t"])
    assert not prediction_ready(first, config(), "2026-11-05 11:00")
    changed = minutes()
    changed.iloc[-1] = 99999
    second = add_price_features([event()], changed, config(), "2026-11-05 11:00")[0]
    pd.testing.assert_series_equal(pd.Series(first), pd.Series(second))


def test_available_nearest_price_predicts_without_a_fixed_two_minute_wait():
    data = minutes().rename(index={pd.Timestamp("2026-11-05 11:02"): pd.Timestamp("2026-11-05 11:01")})
    row = add_price_features([event()], data, config(), "2026-11-05 11:01")[0]
    assert row["p_t_plus_2_actual_time"] == pd.Timestamp("2026-11-05 11:01")
    assert prediction_ready(row, config(), "2026-11-05 11:01")


def test_pending_confirmation_does_not_fabricate_price_inputs():
    row = event()
    row.update(event_confirm_time=pd.NaT, event_status="PRELIMINARY")
    output = add_price_features([row], minutes(), config(), "2026-11-05 11:02")[0]
    assert not prediction_ready(output, config(), "2026-11-05 11:02")
    assert all(output[name] is None for name in PRICE_FEATURES)


def test_price_lookup_never_crosses_trading_day():
    data = minutes()
    data.index = data.index + pd.Timedelta(days=1)
    row = add_price_features([event()], data, config(), "2026-11-06 11:02")[0]
    assert not prediction_ready(row, config(), "2026-11-06 11:02")


def test_runtime_accepts_price_features_without_fixed_delay(runtime_config):
    values = runtime_config.raw
    values["rf"]["features"] = sorted(PRICE_FEATURES)
    values["prediction_delay_minutes"] = 0
    runtime_config.path.write_text(yaml.safe_dump(values))
    loaded = RuntimeConfig(runtime_config.path)
    assert loaded.feature_policy == "available_prefix_prices_v1"


def test_live_publishes_immediately_then_ignores_later_prices(runtime_config, monkeypatch):
    from datetime import datetime
    from test_runtime import MemoryRepository
    from production.services.live import live_cycle
    runtime_config.rf = SimpleNamespace(features=tuple(sorted(PRICE_FEATURES)))
    runtime_config.feature_policy = "available_prefix_prices_v1"
    repository = MemoryRepository()
    repository.prime_live(runtime_config, datetime(2026,11,5,10,58))
    source = pd.DataFrame({"source_id_key": ["1"]})
    monkeypatch.setattr("production.services.live.read_pair", lambda *args: {"books": source, "deals": source})
    pending = event()
    pending["security_key"] = runtime_config.security
    pending.update(event_volume_time=pd.Timestamp("2026-11-05 10:59"),event_start=pd.Timestamp("2026-11-05 10:59"))
    pending.update({name: None for name in PRICE_FEATURES})
    snapshot = [pending]
    monkeypatch.setattr("production.services.live.process_snapshot", lambda *args: (minutes(), snapshot))
    calls = []
    def predict(*args):
        calls.append(1)
        return pd.DataFrame({"RF_prediction": [2], "RF_probability_-2": [.1], "RF_probability_0": [.2], "RF_probability_2": [.7]})
    monkeypatch.setattr("production.services.live.predict_rf", predict)
    class Registry:
        def active(self):
            return object(), {"model_id": "test"}, runtime_config.rf
    first = live_cycle(repository, runtime_config, datetime(2026, 11, 5, 11), Registry())
    assert first["pending_price_inputs"] == 0 and first["predictions"] == 1
    assert first["imputed_predictions"] == 1
    assert len(repository.saved_events) == 1 and calls == [1]
    snapshot[0] = add_price_features([event()], minutes(), config(), "2026-11-05 11:02")[0]
    snapshot[0]["security_key"] = runtime_config.security
    second = live_cycle(repository, runtime_config, datetime(2026, 11, 5, 11, 2), Registry())
    assert second["pending_price_inputs"] == 0 and second["predictions"] == 0
    assert calls == [1] and len(repository.predictions) == 1
    third = live_cycle(repository, runtime_config, datetime(2026, 11, 5, 11, 2, 1), Registry())
    assert third["predictions"] == 0 and calls == [1]
