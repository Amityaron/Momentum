"""Read-only configuration, schema, source and model readiness checks."""
from datetime import timedelta

from production.database.readers import inspect_sources
from production.database.schema import schema_plan
from production.database.repositories import RuntimeRepository
from momentum_common.models import ready_model


def check_stock(connection, stock, *, require_model):
    sources = inspect_sources(connection, stock)
    if any(value["missing_mapping_columns"] for value in sources.values()):
        raise ValueError(f"Missing source columns: {sources}")
    if schema_plan(connection, stock):
        raise ValueError("Existing SQL result tables are missing, no DDL will be executed")
    from pathlib import Path
    state_path = Path(stock.raw["state_file"])
    live_jobs = require_model and stock.raw.get("live_sql_jobs")
    if live_jobs:
        from production.database.prediction_jobs import PredictionJobs
        PredictionJobs(connection, stock).validate()
    if state_path.exists() and not live_jobs:
        try:
            with state_path.open("r+b"):
                pass
        except PermissionError:
            raise RuntimeError(f"Close the Excel runtime workbook: {state_path}") from None
    start, end = stock.training_window()
    result = dict(security=stock.security, status="CONFIG_READY", sources=sources,
                  window_start=str(start), window_end_inclusive=str(end - timedelta(days=1)),
                  window_end_exclusive=str(end), sql_writes=0)
    if require_model:
        if live_jobs:
            from production.database.live_repository import LiveRepository
            repository = LiveRepository(connection, stock)
        else:
            repository = RuntimeRepository(connection, stock)
        bundle = ready_model(repository, stock)
        result.update(status="MODEL_READY", model_id=bundle[1]["model_id"], features=list(bundle[2].features),
                      runtime_compatibility=bundle[1].get("runtime_compatibility"),
                      model_created_at=bundle[1].get("created_at"), model_provenance=bundle[1].get("provenance"),
                      legacy_model_contract=bundle[1].get("provenance",{}).get("calculation_contract") is None)
    return result
