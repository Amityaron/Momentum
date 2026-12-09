"""Known event-time examples for initialization, confirmation and stale suppression."""
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from production.realtime.live_events import mark_published, select_live_events
from production.services.live import live_cycle
from test_runtime import MemoryRepository, runtime_config


def settings(forward=3):
    return SimpleNamespace(calculations={"outliers":{"lookback_minutes":3,"lookforward_minutes":forward}})


def candidate(volume="16:28",confirmation=None,identity=1,diff=-3.):
    anchor=pd.Timestamp("2026-11-05 "+volume)
    confirm=pd.Timestamp("2026-11-05 "+confirmation) if confirmation else pd.NaT
    return dict(event_id=identity,target_date=anchor.normalize(),event_volume_time=anchor,
                event_confirm_time=confirm,event_start=min(anchor,confirm) if confirmation else anchor,
                event_end=max(anchor,confirm) if confirmation else anchor,
                event_status="CONFIRMED" if confirmation else "PRELIMINARY",diff1=diff)


def step(previous,events,clock,*,session="one",observed=None,config=None):
    now=pd.Timestamp("2026-11-05 "+clock)
    wall=pd.Timestamp("2026-11-05 "+observed) if observed else now
    return select_live_events(previous,events,config or settings(),now,wall,session)


def test_first_snapshot_never_publishes_old_events_or_current_candidates():
    result=step(None,[candidate("15:48","15:47"),candidate("16:27","16:26",identity=2)],"16:27")
    assert result.initialized and result.events==[] and result.ignored_history==2
    later=step(result.state,[candidate("15:48","15:47"),candidate("16:27","16:28",identity=2)],"16:28")
    assert later.events==[]


def test_retroactive_new_id_and_full_refresh_do_not_replay_history():
    initial=step(None,[],"16:27")
    result=step(initial.state,[candidate("15:48","15:47"),candidate("15:49","15:50",identity=2)],"16:28")
    assert result.events==[] and result.ignored_history==2
    refresh=step(result.state,[candidate("15:48","15:47")],"16:45")
    assert refresh.events==[]


def test_live_volume_waits_then_accepts_forward_confirmation():
    initial=step(None,[],"16:27")
    opened=step(initial.state,[candidate()],"16:28")
    assert opened.events==[] and opened.state["tracked"]["1"]["phase"]=="OPEN"
    result=step(opened.state,[candidate(confirmation="16:30")],"16:30")
    assert len(result.events)==1 and result.newly_confirmed==1
    assert result.events[0]["event_confirm_time"]==pd.Timestamp("2026-11-05 16:30")


@pytest.mark.parametrize("confirmation,accepted",[("16:25",True),("16:24",False),("16:31",True),("16:32",False),("16:28",False)])
def test_confirmation_matches_configured_three_minute_boundaries(confirmation,accepted):
    initial=step(None,[],"16:27")
    opened=step(initial.state,[candidate()],"16:28")
    result=step(opened.state,[candidate(confirmation=confirmation)],"16:31:59")
    assert bool(result.events)==accepted


def test_closed_window_never_reopens_when_later_recomputation_confirms():
    initial=step(None,[],"16:27")
    opened=step(initial.state,[candidate()],"16:28")
    expired=step(opened.state,[candidate()],"16:32")
    assert expired.expired==1 and expired.events==[]
    late=step(expired.state,[candidate(confirmation="16:29")],"16:58")
    assert late.events==[] and late.state["tracked"]["1"]["phase"]=="EXPIRED"


def test_forward_window_comes_from_config_without_separate_age_parameter():
    config=settings(forward=1)
    initial=step(None,[],"16:27",config=config)
    opened=step(initial.state,[candidate()],"16:28",config=config)
    expired=step(opened.state,[candidate(confirmation="16:29")],"16:30",config=config)
    assert expired.events==[] and expired.expired==1


def test_confirmed_snapshot_is_frozen_then_published_once():
    initial=step(None,[],"16:27")
    first=step(initial.state,[candidate(confirmation="16:27",diff=-3.)],"16:28")
    changed=step(first.state,[candidate(confirmation="16:29",diff=-9.)],"16:29")
    assert changed.events[0]["diff1"]==-3.
    assert changed.events[0]["event_confirm_time"]==pd.Timestamp("2026-11-05 16:27")
    mark_published(changed.state,changed.events[0])
    later=step(changed.state,[candidate(confirmation="16:30",diff=-12.)],"16:30")
    assert later.events==[] and "event" not in later.state["tracked"]["1"]


def test_restart_and_day_rollover_initialize_without_replay():
    initial=step(None,[],"16:27")
    first=step(initial.state,[candidate(confirmation="16:27")],"16:28")
    restarted=step(first.state,[candidate(confirmation="16:27")],"16:29",session="new-process")
    assert restarted.initialized and restarted.events==[]
    tomorrow=select_live_events(first.state,[],settings(),pd.Timestamp("2026-11-06 10:30"),pd.Timestamp("2026-11-06 10:30"),"one")
    assert tomorrow.initialized and tomorrow.state["date"]=="2026-11-06"


def test_slow_initial_load_does_not_publish_events_from_its_backlog():
    initial=step(None,[candidate("16:23","16:22")],"16:23",observed="16:26")
    result=step(initial.state,[candidate("16:24","16:25",identity=2),candidate("16:26","16:25",identity=3)],"16:27")
    assert [event["event_id"] for event in result.events]==[3]
    assert result.ignored_history==1


def test_slow_cycle_does_not_publish_after_configured_window_closed():
    initial=step(None,[],"16:27")
    result=step(initial.state,[candidate(confirmation="16:27")],"16:28",observed="16:50")
    assert result.events==[] and result.ignored_history==1


def test_confirmed_event_missing_prices_expires_instead_of_alerting_later():
    initial=step(None,[],"16:27")
    confirmed=step(initial.state,[candidate(confirmation="16:27")],"16:28")
    assert len(confirmed.events)==1
    expired=step(confirmed.state,[candidate(confirmation="16:27")],"16:32")
    assert expired.events==[] and expired.expired==1


def test_startup_integration_has_no_outlier_or_prediction_writes(runtime_config,monkeypatch):
    import production.services.live as module
    source=pd.DataFrame({"source_id_key":["1"]})
    snapshots=[candidate("15:48","15:47")]
    monkeypatch.setattr(module,"read_pair",lambda *args:{"books":source,"deals":source})
    monkeypatch.setattr(module,"process_snapshot",lambda *args:(source,snapshots))
    monkeypatch.setattr(module,"predict_rf",lambda *args:pytest.fail("Historical startup must not predict"))
    class Registry:
        def active(self):return object(),{"model_id":"test"},runtime_config.rf
    repository=MemoryRepository()
    first=live_cycle(repository,runtime_config,datetime(2026,11,5,16,27),Registry())
    assert first["status"]=="INITIALIZED" and first["ignored_historical_events"]==1
    assert repository.saved_events=={} and repository.predictions==[]
    snapshots.append(candidate("15:50","15:51",identity=2))
    second=live_cycle(repository,runtime_config,datetime(2026,11,5,16,28),Registry())
    assert second["events"]==0 and second["ignored_historical_events"]==1
    assert repository.saved_events=={} and repository.predictions==[]



def test_accepted_event_commits_prediction_even_when_inference_crosses_window(runtime_config,monkeypatch):
    import production.services.live as module
    source=pd.DataFrame({"source_id_key":["1"]})
    snapshots=[candidate(confirmation="16:27")]
    monkeypatch.setattr(module,"read_pair",lambda *args:{"books":source,"deals":source})
    monkeypatch.setattr(module,"process_snapshot",lambda *args:(source,snapshots))
    def slow_predict(*args):
        runtime_config.now=lambda:datetime(2026,11,5,17,0)
        return pd.DataFrame({"RF_prediction":[2],"RF_probability_-2":[.1],"RF_probability_0":[.2],"RF_probability_2":[.7]})
    monkeypatch.setattr(module,"predict_rf",slow_predict)
    class Registry:
        def active(self):return object(),{"model_id":"test"},runtime_config.rf
    repository=MemoryRepository()
    repository.prime_live(runtime_config,datetime(2026,11,5,16,27))
    result=live_cycle(repository,runtime_config,datetime(2026,11,5,16,28),Registry())
    assert result["predictions"]==1 and result["expired_unpublished_events"]==0
    assert len(repository.predictions)==1 and len(repository.saved_events)==1



def test_early_session_waits_for_stage_without_publication_or_false_initialization(runtime_config,monkeypatch):
    import production.services.live as module
    source=pd.DataFrame({"source_id_key":["1"]})
    monkeypatch.setattr(module,"read_pair",lambda *args:{"books":source,"deals":source})
    def insufficient(*args):
        raise ValueError("Insufficient eligible Book history for current-day Stage, unavailable history is not Stage N")
    monkeypatch.setattr(module,"process_snapshot",insufficient)
    class Registry:
        def active(self):return object(),{"model_id":"test"},runtime_config.rf
    runtime_config.schedule["open"]="10:07"
    repository=MemoryRepository()
    result=live_cycle(repository,runtime_config,datetime(2026,11,5,10,7),Registry())
    assert result["status"]=="WAITING_FOR_STAGE_HISTORY"
    assert repository.saved_events=={} and repository.predictions==[] and repository.states=={}
