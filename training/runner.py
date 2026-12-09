"""Independent labels and configured-window SQL training with explicit session policy."""
from copy import copy
from datetime import datetime, timedelta
from time import perf_counter

from momentum_common.event_sources import preparation_config
from momentum_common.checks import check_stock
from momentum_common.errors import failure_code
from production.database.readers import read_source
from production.database.repositories import RuntimeRepository
from production.model_registry import ModelRegistry
from production.mysql_connection import connect_mysql
from production.services.labels import complete_day_labels
from production.services.training import train_from_sql
from training.bootstrap import bootstrap, preparation_signature
from training.policy import check_training_session, check_training_window, training_locks
from training.sql_daily import complete_sql_labels, sql_event_check
from training.stage_preparation import require_stage_preparation
from production.security_identity import artifact_key


def run_stock(system, stock, log, *, check=False):
    started = perf_counter()
    emit = lambda code, message, **values: log.emit(code, message, security=stock.security, **values)
    with connect_mysql(stock.db) as connection:
        now = stock.now()
        training = stock.resolved_training(now)
        if training is not stock.training:
            stock = copy(stock)
            stock.training = training
        result = check_stock(connection, stock, require_model=False)
        start, end = stock.training_window()
        check_training_window(stock, now)
        repository = RuntimeRepository(connection, stock)
        preparation = preparation_config(stock)
        event_repository = RuntimeRepository(connection, preparation)
        if not stock.timestamp_verified:
            raise ValueError("SOURCE_TIME_UNVERIFIED: CSV timestamp semantics need confirmation against the original export")
        mode = stock.training["mode"]
        if check and mode == "sql":
            return {**result, **sql_event_check(repository, stock)}
        if check:
            from momentum_common.sources import HistoryReader
            from training.bootstrap import validate_coverage
            directory = system.paths["reports"] / log.run_id / artifact_key(stock.security)
            directory.mkdir(parents=True, exist_ok=True)
            _, coverage, conflicts = HistoryReader(connection, stock, emit).read(start - timedelta(days=stock.warmup_days), end)
            coverage.to_csv(directory / "coverage.csv", index=False)
            missing = validate_coverage(stock, coverage, start, end, conflicts)
            return {**result, "status": "SOURCES_CHECKED", "coverage_path": str(directory / "coverage.csv"),
                    "missing_dates": len(missing), "source_completeness": "DATE_PRESENCE_ONLY", "sql_writes": 0}
        result.pop("sql_writes", None)
        if check_training_session(stock, now):
            emit("TRAINING_DURING_MARKET", "Training allowed during this market session. Daily labels still use closed trading dates", stage="training", level="WARNING")
        with training_locks(event_repository, stock):
            if mode == "sql":
                require_stage_preparation(event_repository, preparation)
            record = {} if mode == "sql" else event_repository.get_state("historical_bootstrap")
            needs_bootstrap = mode != "sql" and (not record or record.get("preparation_signature") != preparation_signature(preparation))
            if mode == "bootstrap" or (mode == "auto" and needs_bootstrap):
                directory = system.paths["reports"] / log.run_id / artifact_key(stock.security) / "bootstrap"
                result["bootstrap"] = bootstrap(event_repository, preparation, directory, now, emit)
            elif mode == "daily" and needs_bootstrap:
                raise ValueError("No completed preparation for this training range. Use training.mode: auto")
            result["training_mode"] = mode
            result["labels"] = []
            if mode == "sql":
                emit("SQL_DAILY_TRAINING", "Label saved SQL Outliers and train RF without annual source preparation", stage="training")
                result["labels"] = complete_sql_labels(event_repository, preparation, now, system.paths["reports"]/log.run_id/artifact_key(stock.security)/"sql_labels", emit)
                if hasattr(stock, "eligible_training_dates"):
                    del stock.eligible_training_dates
            for day in ([] if mode == "sql" else stock.label_days(now)):
                start_day = datetime.combine(day, datetime.min.time())
                deals = read_source(connection, stock, "deals", start_day, start_day + timedelta(days=1))
                connection.rollback()
                labels = complete_day_labels(event_repository, preparation, day, deals, now)
                result["labels"].append(dict(date=str(day), **labels))
                emit("LABELS_COMPLETED", "Saved event labels completed", stage="labels", date=str(day), **labels)
            result["preparation"] = result.get("bootstrap", record) or {}
            if stock.training["allow_partial_history"] and mode != "sql":
                stock.eligible_training_dates = result["preparation"].get("eligible_dates")
            trained = train_from_sql(repository, stock, end - timedelta(days=1), now, activate=False)
            # The configured historical range is the explicit user choice.
            ModelRegistry(repository, stock).activate(trained["model_path"], now, allow_older=True)
            trained["activated"] = True
            result.update(status="MODEL_PUBLISHED", training=trained, duration_seconds=perf_counter()-started)
            emit("MODEL_PUBLISHED", "Verified model published for the next trading session", stage="model", model_path=trained["model_path"], model_id=trained["model_id"], window_start=str(start), window_end_inclusive=str(end - timedelta(days=1)))
            return result


def run_training(system, log, *, check=False):
    from training.reporting import write_training_report
    results = []
    if not check:
        write_training_report(system, log.run_id, results)
    for stock in system.enabled():
        try:
            result = run_stock(system, stock, log, check=check)
            results.append(result)
        except Exception as exc:
            code = failure_code(exc,"TRAINING_FAILED")
            log.failure(code, exc, security=stock.security, stage="training")
            results.append(dict(security=stock.security, status="FAILED", error_type=type(exc).__name__, message=str(exc)))
        if not check:
            write_training_report(system, log.run_id, results)
    log.summary(results)
    return 1 if any(row["status"] == "FAILED" for row in results) else 0
