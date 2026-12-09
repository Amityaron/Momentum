"""Clock-driven delay tests without sleeping or accessing the SQL server."""
from copy import deepcopy
from datetime import datetime
from types import SimpleNamespace
import pandas as pd
import pytest
import yaml
from test_runtime import MemoryRepository, runtime_config
from test_live_once_per_event import prepare
from production.services.live import live_cycle


def pending_setup(runtime_config, monkeypatch, **overrides):
    runtime_config.raw["prediction_delay_minutes"] = 2
    snapshots, calls, registry = prepare(monkeypatch, runtime_config)
    snapshots[0].update(overrides)
    repository = MemoryRepository()
    repository.prime_live(runtime_config, datetime(2026,11,5,10,59))
    return repository, snapshots, calls, registry


def test_waits_until_exact_due_time_and_publishes_once(runtime_config, monkeypatch):
    repository, snapshots, calls, registry = pending_setup(runtime_config,monkeypatch)
    for now in [datetime(2026,11,5,11,1), datetime(2026,11,5,11,2,59)]:
        result = live_cycle(repository,runtime_config,now,registry)
        assert result["predictions"] == 0 and result["pending_prediction_delay"] == 1
        assert len(repository.saved_events) == 1 and repository.predictions == [] and calls == []
    assert live_cycle(repository,runtime_config,datetime(2026,11,5,11,3),registry)["predictions"] == 1
    assert live_cycle(repository,runtime_config,datetime(2026,11,5,11,4),registry)["predictions"] == 0
    assert len(calls) == len(repository.predictions) == 1


def test_confirmed_event_survives_end_of_confirmation_window(runtime_config,monkeypatch):
    repository, snapshots, calls, registry = pending_setup(runtime_config,monkeypatch,
        event_confirm_time=pd.Timestamp("2026-11-05 11:03"),event_end=pd.Timestamp("2026-11-05 11:03"))
    first = live_cycle(repository,runtime_config,datetime(2026,11,5,11,3,10),registry)
    assert first["pending_prediction_delay"] == 1
    waiting = live_cycle(repository,runtime_config,datetime(2026,11,5,11,4,30),registry)
    assert waiting["pending_prediction_delay"] == 1 and waiting["expired_unpublished_events"] == 0
    final = live_cycle(repository,runtime_config,datetime(2026,11,5,11,5),registry)
    assert final["predictions"] == 1 and len(repository.predictions) == 1


def test_restart_recovers_only_previously_saved_pending_event(runtime_config,monkeypatch):
    repository, snapshots, calls, registry = pending_setup(runtime_config,monkeypatch)
    live_cycle(repository,runtime_config,datetime(2026,11,5,11,1),registry)
    restarted = MemoryRepository()
    restarted.states = deepcopy(repository.states)
    restarted.saved_events = deepcopy(repository.saved_events)
    snapshots.append(dict(snapshots[0],event_id=99,event_volume_time=pd.Timestamp("2026-11-05 10:00")))
    result = live_cycle(restarted,runtime_config,datetime(2026,11,5,11,3),registry,tracking_session="restarted")
    assert result["status"] == "INITIALIZED" and result["predictions"] == 1
    assert set(restarted.saved_events) == {1000660}
    assert restarted.predictions[0][0] == 1000660


def test_prices_are_refreshed_once_at_due_time_including_serialized_timestamps(runtime_config,monkeypatch):
    runtime_config.rf = SimpleNamespace(features=("pct_change_p_t_plus_2_vs_p_t",))
    repository, snapshots, calls, registry = pending_setup(runtime_config,monkeypatch)
    minutes = pd.DataFrame({"price_1m":[100.,110.]},index=pd.to_datetime(["2026-11-05 11:01","2026-11-05 11:03"]))
    monkeypatch.setattr("production.services.live.process_snapshot",lambda *args:(minutes,snapshots))
    live_cycle(repository,runtime_config,datetime(2026,11,5,11,1),registry)
    entry = repository.states["live_event_tracking"]["tracked"]["1000660"]
    entry["event"] = {key:(value.isoformat() if isinstance(value,pd.Timestamp) else value) for key,value in entry["event"].items()}
    seen = []
    def predict(model, frame, features):
        seen.append(frame.iloc[0].to_dict())
        return pd.DataFrame({"RF_prediction":[2],"RF_probability_-2":[.1],"RF_probability_0":[.2],"RF_probability_2":[.7]})
    monkeypatch.setattr("production.services.live.predict_rf",predict)
    final = live_cycle(repository,runtime_config,datetime(2026,11,5,11,3),registry)
    assert final["predictions"] == 1 and final["imputed_predictions"] == 0
    assert seen[0]["pct_change_p_t_plus_2_vs_p_t"] == pytest.approx(10.)
    assert repository.saved_events[1000660][1]["p_t_plus_2_actual_time"] == pd.Timestamp("2026-11-05 11:03")


def test_missing_future_price_after_delay_still_predicts_once(runtime_config,monkeypatch):
    runtime_config.rf = SimpleNamespace(features=("pct_change_p_t_plus_2_vs_p_t",))
    repository, snapshots, calls, registry = pending_setup(runtime_config,monkeypatch)
    minutes = pd.DataFrame({"price_1m":[100.]},index=pd.to_datetime(["2026-11-05 11:01"]))
    monkeypatch.setattr("production.services.live.process_snapshot",lambda *args:(minutes,snapshots))
    live_cycle(repository,runtime_config,datetime(2026,11,5,11,1),registry)
    final = live_cycle(repository,runtime_config,datetime(2026,11,5,11,3),registry)
    assert final["predictions"] == 1 and final["imputed_predictions"] == 1
    assert len(calls) == 1


def test_last_session_event_finishes_after_close_without_new_events(runtime_config,monkeypatch):
    repository, snapshots, calls, registry = pending_setup(runtime_config,monkeypatch,
        event_start=pd.Timestamp("2026-11-05 17:18"),event_volume_time=pd.Timestamp("2026-11-05 17:18"),
        event_confirm_time=pd.Timestamp("2026-11-05 17:19"),event_end=pd.Timestamp("2026-11-05 17:19"))
    repository.prime_live(runtime_config,datetime(2026,11,5,17,17))
    first = live_cycle(repository,runtime_config,datetime(2026,11,5,17,19),registry)
    assert first["pending_prediction_delay"] == 1
    snapshots.append(dict(snapshots[0],event_id=99,event_volume_time=pd.Timestamp("2026-11-05 17:20")))
    final = live_cycle(repository,runtime_config,datetime(2026,11,5,17,21),registry)
    assert final["predictions"] == 1 and set(repository.saved_events) == {1000660}
    assert live_cycle(repository,runtime_config,datetime(2026,11,5,18),registry)["status"] == "OUTSIDE_SESSION"


def test_failed_delayed_prediction_keeps_pending_event_for_retry(runtime_config,monkeypatch):
    repository, snapshots, calls, registry = pending_setup(runtime_config,monkeypatch)
    live_cycle(repository,runtime_config,datetime(2026,11,5,11,1),registry)
    original = repository.save_prediction
    def fail(*args):
        original(*args)
        raise RuntimeError("commit failed")
    monkeypatch.setattr(repository,"save_prediction",fail)
    with pytest.raises(RuntimeError,match="commit failed"):
        live_cycle(repository,runtime_config,datetime(2026,11,5,11,3),registry)
    assert len(repository.saved_events) == 1 and repository.predictions == []
    assert repository.states["live_event_tracking"]["tracked"]["1000660"]["phase"] == "WAITING_PREDICTION"
    monkeypatch.setattr(repository,"save_prediction",original)
    assert live_cycle(repository,runtime_config,datetime(2026,11,5,11,4),registry)["predictions"] == 1


def test_independent_events_do_not_block_each_other(runtime_config,monkeypatch):
    repository, snapshots, calls, registry = pending_setup(runtime_config,monkeypatch)
    live_cycle(repository,runtime_config,datetime(2026,11,5,11,1),registry)
    snapshots.append(dict(snapshots[0],event_id=1000662,event_volume_time=pd.Timestamp("2026-11-05 11:02"),
                          event_confirm_time=pd.Timestamp("2026-11-05 11:03"),event_start=pd.Timestamp("2026-11-05 11:02"),
                          event_end=pd.Timestamp("2026-11-05 11:03")))
    middle = live_cycle(repository,runtime_config,datetime(2026,11,5,11,3),registry)
    assert middle["predictions"] == 1 and middle["pending_prediction_delay"] == 1
    assert live_cycle(repository,runtime_config,datetime(2026,11,5,11,5),registry)["predictions"] == 1
    assert len(repository.predictions) == 2
