"""Only the explicitly authorized 14-to-3 history migration is accepted."""
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from momentum_common.config import SystemConfig
from momentum_common.models import verify_calculation_contract

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def setup(tmp_path):
    raw=yaml.safe_load((ROOT/"config/system.yaml").read_text(encoding="utf-8"))
    raw["root"]=str(ROOT)
    raw["paths"]={name:str(tmp_path/name) for name in raw["paths"]}
    raw["securities"]=[raw["securities"][0]]
    raw["securities"][0]["history_days"]=14
    raw["securities"][0]["trading"]["allow_model_history_window_change"]=False
    path=tmp_path/"system.yaml"
    def load(mapping):
        path.write_text(yaml.safe_dump(mapping),encoding="utf-8")
        return SystemConfig(path).enabled()[0]
    old=load(raw)
    metadata={"model_id":"original-model", "provenance":{"calculation_contract":old.raw["calculation_contract"]}}
    return raw,load,metadata


def test_explicit_history_migration_preserves_training_provenance(setup):
    raw,load,metadata=setup
    before=deepcopy(metadata)
    row=raw["securities"][0]
    row["history_days"]=3
    row["trading"]["allow_model_history_window_change"]=True
    result=verify_calculation_contract(metadata,load(raw))
    assert result["mode"]=="AUTHORIZED_HISTORY_WINDOW_CHANGE"
    assert result["model_config_history_days"]==14 and result["runtime_history_days"]==3
    assert metadata==before


@pytest.mark.parametrize("permission",[False,None])
def test_migration_is_rejected_without_explicit_permission(setup,permission):
    raw,load,metadata=setup
    row=raw["securities"][0]
    row["history_days"]=3
    if permission is None:
        row["trading"].pop("allow_model_history_window_change")
    with pytest.raises(ValueError,match="retrain before trading"):
        verify_calculation_contract(metadata,load(raw))


@pytest.mark.parametrize("change",["stage","z","source","engine"])
def test_history_permission_does_not_bypass_other_calculation_changes(setup,change,monkeypatch):
    raw,load,metadata=setup
    row=raw["securities"][0]
    row["history_days"]=3
    row["trading"]["allow_model_history_window_change"]=True
    if change=="stage": row["calculations"]["stage"]["historical_days"]=2
    if change=="z": row["calculations"]["outliers"]["z_low"]=-3
    if change=="source": row["sources"]["books"]["time_column"]="created_at"
    if change=="engine": monkeypatch.setattr("momentum_common.config.engine_hashes",lambda:{"engine":"changed"})
    with pytest.raises(ValueError,match="retrain before trading"):
        verify_calculation_contract(metadata,load(raw))


def test_other_history_migrations_remain_blocked(setup):
    raw,load,metadata=setup
    row=raw["securities"][0]
    row["history_days"]=2
    row["trading"]["allow_model_history_window_change"]=True
    with pytest.raises(ValueError,match="retrain before trading"):
        verify_calculation_contract(metadata,load(raw))


def test_poll_interval_does_not_change_calculation_contract(setup):
    raw,load,metadata=setup
    raw["securities"][0]["trading"]["poll_seconds"]=20
    assert verify_calculation_contract(metadata,load(raw))["mode"]=="EXACT"


@pytest.mark.parametrize("permission",["true",1,None])
def test_history_permission_requires_boolean(setup,permission):
    raw,load,metadata=setup
    raw["securities"][0]["trading"]["allow_model_history_window_change"]=permission
    with pytest.raises(ValueError,match="must be true or false"):
        load(raw)



def test_approved_early_open_and_history_change_keep_original_provenance(setup):
    raw,load,metadata=setup
    row=raw["securities"][0]
    row["trading"]["open"]="10:20"
    row["trading"]["allow_model_open_time_change"]=False
    old=load(raw)
    metadata={"provenance":{"calculation_contract":old.raw["calculation_contract"]}}
    before=deepcopy(metadata)
    row["history_days"]=3
    row["trading"].update(open="10:07",allow_model_open_time_change=True,allow_model_history_window_change=True)
    new=load(raw)
    snapshot=deepcopy(new.calculation_contract_components)
    result=verify_calculation_contract(metadata,new)
    assert result["mode"]=="AUTHORIZED_RUNTIME_WINDOW_CHANGE"
    assert result["authorized_changes"]==["history_days","open"]
    assert result["model_config_open"]=="10:20" and result["runtime_open"]=="10:07"
    assert metadata==before and new.calculation_contract_components==snapshot


@pytest.mark.parametrize("permission,opening,close,accepted",[(True,"10:07","17:20",True),(False,"10:07","17:20",False),(True,"10:06","17:20",False),(True,"10:07","17:25",False)])
def test_early_open_exception_is_narrow(setup,permission,opening,close,accepted):
    raw,load,metadata=setup
    row=raw["securities"][0]
    row["trading"].update(open="10:20",allow_model_open_time_change=False)
    old=load(raw)
    metadata={"provenance":{"calculation_contract":old.raw["calculation_contract"]}}
    row["trading"].update(open=opening,close=close,allow_model_open_time_change=permission)
    if accepted:
        assert verify_calculation_contract(metadata,load(raw))["mode"]=="AUTHORIZED_OPEN_TIME_CHANGE"
    else:
        with pytest.raises(ValueError,match="retrain before trading"):
            verify_calculation_contract(metadata,load(raw))


@pytest.mark.parametrize("permission",["true",1,None])
def test_open_permission_requires_boolean(setup,permission):
    raw,load,metadata=setup
    raw["securities"][0]["trading"]["allow_model_open_time_change"]=permission
    with pytest.raises(ValueError,match="allow_model_open_time_change must be true or false"):
        load(raw)


def test_actual_trading_starts_at_1007_on_weekday_and_friday(setup):
    from datetime import datetime
    raw,load,metadata=setup
    raw["securities"][0]["trading"]["open"]="10:07"
    stock=load(raw)
    assert not stock.during_market(datetime(2026,11,10,10,6,59))
    assert stock.during_market(datetime(2026,11,10,10,7))
    assert stock.during_market(datetime(2026,11,10,17,20))
    assert not stock.during_market(datetime(2026,11,10,17,20,1))
    assert stock.during_market(datetime(2026,11,6,10,7))
    assert not stock.during_market(datetime(2026,11,6,15,0,1))
    assert not stock.during_market(datetime(2026,11,8,10,7))
    from production.realtime.processor import runtime_minute_settings
    settings=runtime_minute_settings(stock)
    assert settings.after_start==settings.friday_start=="10:07"
