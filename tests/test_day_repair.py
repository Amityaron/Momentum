"""Closed-day reconciliation preserves SQL links and never writes predictions."""
from contextlib import nullcontext
from datetime import date,datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from test_state_events import repository,event
from training.day_repair import persist_repaired_day,preserve_event_identities


def test_repair_updates_adds_labels_and_excludes_without_deleting_or_predicting(repository):
    day=date(2026,11,5)
    now=datetime(2026,11,5,18)
    first=event()
    second=dict(event(),event_id=1000661)
    with repository.transaction():
        repository.save_event(first,now,"old")
        repository.save_event(second,now,"old")
        repository.connection.database.execute("INSERT INTO predictions (security_key,target_date,event_id,status) VALUES ('00662577','2026-11-05',1000660,'ACTIVE')")
        repository.connection.database.execute("INSERT INTO predictions (security_key,target_date,event_id,status) VALUES ('00662577','2026-11-05',1000661,'ACTIVE')")
    existing=repository.events(day,date(2026,11,6))
    before=repository.connection.database.execute("SELECT * FROM predictions ORDER BY event_id").fetchall()
    repaired=[dict(first,diff1=-8.,event_status="CONFIRMED"),dict(first,event_id=1000662,diff1=-5.,event_status="CONFIRMED")]
    labels=[dict(target_date=day,event_id=row["event_id"],Y=2,Y_hat=2,target=-2,requested=now,actual=now,status="COMPLETE") for row in repaired]
    result=persist_repaired_day(repository,repository.config,day,repaired,labels,existing,now)
    assert result["inserted_events"]==1 and result["updated_events"]==1
    assert result["excluded_event_ids"]==[1000661] and result["predictions_written"]==0
    rows=repository.events(day,date(2026,11,6)).set_index("event_id")
    assert len(rows)==3 and rows.loc[1000660,"diff1"]==-8.
    assert rows.loc[1000660,"Y_agg"]==2 and rows.loc[1000660,"Y_hat_at_p_t_plus_2"]==-2
    assert rows.loc[1000661,"event_status"]=="CANCELLED"
    assert pd.isna(rows.loc[1000661,"Y_agg"]) and pd.isna(rows.loc[1000661,"Y_hat_at_p_t_plus_2"])
    assert repository.connection.database.execute("SELECT * FROM predictions ORDER BY event_id").fetchall()==before
    assert not any("DELETE" in sql or "UPDATE predictions" in sql or "INSERT INTO predictions" in sql for sql in repository.connection.calls)


def test_failed_label_update_rolls_back_day_repair(repository,monkeypatch):
    now=datetime(2026,11,5,18)
    first=event()
    with repository.transaction():repository.save_event(first,now,"old")
    before=repository.connection.database.execute("SELECT * FROM outliers").fetchall()
    existing=repository.events(date(2026,11,5),date(2026,11,6))
    def fail(*args):raise ValueError("label failure")
    monkeypatch.setattr(repository,"update_labels",fail)
    with pytest.raises(ValueError,match="label failure"):
        persist_repaired_day(repository,repository.config,date(2026,11,5),[dict(first,diff1=-9.)],[],existing,now)
    assert repository.connection.database.execute("SELECT * FROM outliers").fetchall()==before
    assert repository.get_state("last_day_repair") is None


def test_legacy_event_identity_is_preserved_by_volume_anchor():
    anchor=pd.Timestamp("2026-11-05 11:00")
    existing=pd.DataFrame([dict(event_id=17,event_volume_time=anchor)])
    result=preserve_event_identities([dict(event_id=1000660,event_volume_time=anchor)],existing)
    assert result[0]["event_id"]==17


def test_ambiguous_existing_anchors_block_reconciliation():
    anchor=pd.Timestamp("2026-11-05 11:00")
    existing=pd.DataFrame([dict(event_id=17,event_volume_time=anchor),dict(event_id=18,event_volume_time=anchor)])
    with pytest.raises(ValueError,match="Several existing"):
        preserve_event_identities([dict(event_id=1000660,event_volume_time=anchor)],existing)


def test_all_repairs_finish_before_sql_training_starts(tmp_path,monkeypatch):
    import training.repair_runner as runner
    stocks=[SimpleNamespace(security=key,db=None,now=lambda:datetime(2026,11,10,18),training_window=lambda:(date(2025,11,8),date(2026,11,11))) for key in ["00224014","01156926"]]
    system=SimpleNamespace(enabled=lambda:stocks,paths={"reports":tmp_path})
    order=[]
    class Connection:
        def __enter__(self):return self
        def __exit__(self,*args):pass
    monkeypatch.setattr(runner,"connect_mysql",lambda *args:Connection())
    monkeypatch.setattr(runner,"RuntimeRepository",lambda *args:object())
    monkeypatch.setattr(runner,"check_stock",lambda *args,**kwargs:None)
    monkeypatch.setattr(runner,"check_training_session",lambda *args:None)
    monkeypatch.setattr(runner,"check_training_window",lambda *args:None)
    monkeypatch.setattr(runner,"training_locks",lambda *args:nullcontext())
    monkeypatch.setattr(runner,"prediction_counts",lambda *args:{"rows":219,"max_prediction_id":224})
    monkeypatch.setattr(runner,"write_report",lambda *args:tmp_path/"report.md")
    def repair(repository,stock,*args):
        order.append(("repair",stock.security))
        return {"predictions_written":0}
    def train(repository,stock,*args,**kwargs):
        assert all(("repair",s.security) in order for s in stocks)
        order.append(("train",stock.security))
        return dict(model_path="verified.joblib",training_rows=100,training_dates=10)
    monkeypatch.setattr(runner,"repair_day",repair)
    monkeypatch.setattr(runner,"train_from_sql",train)
    summaries=[]
    log=SimpleNamespace(run_id="test",emit=lambda *args,**kwargs:None,failure=lambda *args,**kwargs:pytest.fail("Unexpected failure"),summary=lambda rows:summaries.extend(rows))
    assert runner.run(system,log,date(2026,11,10))==0
    assert [kind for kind,key in order]==["repair","repair","train","train"]
    assert all(row["status"]=="MODEL_PUBLISHED" for row in summaries)



def test_price_repair_handles_events_that_were_already_enriched():
    from training.day_repair import complete_event_prices
    from test_runtime_prices import event as price_event, minutes, config
    first=complete_event_prices([price_event()],minutes(),config())
    assert first[0]["pct_change_p_t_plus_2_vs_p_t"]==pytest.approx(10.)
    assert first[0]["event_status"]=="HISTORICAL"
    second=complete_event_prices(first,minutes(),config())
    pd.testing.assert_frame_equal(pd.DataFrame(first),pd.DataFrame(second),check_exact=True)
