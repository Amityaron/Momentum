"""Narrow, explicit runtime compatibility without rewriting model provenance."""
from itertools import product

from production.database.repositories import payload_hash


def assess_calculation_contract(metadata, config):
    trained = metadata.get("provenance", {}).get("calculation_contract")
    current = config.raw.get("calculation_contract")
    if trained is None:
        return {"mode": "LEGACY_UNVERIFIED"}
    if trained == current:
        return {"mode": "EXACT"}
    components = getattr(config, "calculation_contract_components", None)
    if components:
        approved = _authorized_window_change(trained, components, config)
        if approved is not None:
            return approved
    raise ValueError("Model calculations differ from the current configuration, retrain before trading")


def _authorized_window_change(trained, components, config):
    current_days = config.raw["history_days"]
    current_open = components["schedule"]["open"]
    days = [current_days]
    openings = [current_open]
    if config.raw.get("allow_model_history_window_change", False) and current_days == 3:
        days.append(14)
    if config.raw.get("allow_model_open_time_change", False) and current_open == "10:07":
        openings.append("10:20")
    for previous_days, previous_open in product(days, openings):
        previous = {**components, "history_days": previous_days,
                    "schedule": {**components["schedule"], "open": previous_open}}
        if trained != payload_hash(previous):
            continue
        changed = []
        if previous_days != current_days:
            changed.append("history_days")
        if previous_open != current_open:
            changed.append("open")
        if not changed:
            continue
        mode = {("history_days",): "AUTHORIZED_HISTORY_WINDOW_CHANGE",
                ("open",): "AUTHORIZED_OPEN_TIME_CHANGE"}.get(tuple(changed), "AUTHORIZED_RUNTIME_WINDOW_CHANGE")
        return {"mode": mode, "authorized_changes": changed,
                "model_config_history_days": previous_days, "runtime_history_days": current_days,
                "model_config_open": previous_open, "runtime_open": current_open,
                "warning": "Approved input-window changes may change Z scores, early-session features and event selection. Prediction parity is not certified"}
    return None
