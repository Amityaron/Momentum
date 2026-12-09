"""Complete approved November 10 labels and retrain the six SQL models."""
import argparse
from datetime import date, datetime, timedelta
import getpass
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from momentum_common.config import SystemConfig
from momentum_common.logging import RunLog
from production.database.readers import read_source
from production.database.repositories import RuntimeRepository, clean
from production.mysql_connection import connect_mysql
from production.services.training import train_from_sql
from training.excluded_labels import label_approved_events
from training.policy import training_locks
from training.relabel_report import write_report
from training.repair_runner import prediction_counts

DAY = date(2026, 11, 10)


def run(system, log, approved):
    stocks = system.enabled()
    if len(stocks) != 6 or set(approved) != {stock.security for stock in stocks}:
        raise ValueError("This approved operation requires the six existing securities")
    for stock in stocks:
        if stock.training_window()[1] != DAY + timedelta(days=1):
            raise ValueError("Training must end on November 10 inclusive")
    directory = system.paths["reports"] / log.run_id
    results = []
    audit = dict(before=prediction_counts(system, DAY))
    write_report(directory, results, audit)
    for stock in stocks:
        row = dict(security=stock.security, status="LABELS_FAILED")
        try:
            with connect_mysql(stock.db) as connection:
                repository = RuntimeRepository(connection, stock)
                with training_locks(repository, stock):
                    existing = repository.events(DAY, DAY + timedelta(days=1))
                    connection.rollback()
                    destination = directory / stock.security
                    destination.mkdir(parents=True, exist_ok=True)
                    (destination / "before.json").write_text(json.dumps(clean(existing.to_dict("records")), indent=2), encoding="utf-8")
                    log.emit("APPROVED_Y_STARTED", "Computing Y for approved existing November 10 events", security=stock.security, events=len(approved[stock.security]))
                    start = datetime.combine(DAY, datetime.min.time())
                    deals = read_source(connection, stock, "deals", start, start + timedelta(days=1))
                    connection.rollback()
                    labels = label_approved_events(repository, stock, DAY, approved[stock.security], deals)
                    (destination / "labels.json").write_text(json.dumps(clean(labels), indent=2), encoding="utf-8")
                    row.update(status="LABELS_COMPLETED", labelled=len(labels),
                               valid_targets=sum(item["target"] in [-2,0,2] for item in labels),
                               missing_targets=[item["event_id"] for item in labels if item["target"] is None])
                    saved = repository.events(DAY, DAY + timedelta(days=1))
                    connection.rollback()
                    if saved[["Y_agg","Y_hat"]].isna().any().any():
                        raise ValueError("Missing November 10 SQL Y values remain")
                    (destination / "after.json").write_text(json.dumps(clean(saved.to_dict("records")), indent=2), encoding="utf-8")
                    row["total_labelled_sql_rows"] = len(saved)
            log.emit("APPROVED_Y_COMPLETED", "SQL Y values saved and checked", security=stock.security, **{k:v for k,v in row.items() if k!="security"})
        except Exception as exc:
            row.update(status="LABELS_FAILED", message=str(exc), error_type=type(exc).__name__)
            log.failure("APPROVED_Y_FAILED", exc, security=stock.security)
        results.append(row)
        write_report(directory, results, audit)
    if all(row["status"] == "LABELS_COMPLETED" for row in results):
        for stock, row in zip(stocks, results):
            try:
                log.emit("SQL_RF_TRAINING_STARTED", "Training RF from SQL Outliers through November 10 inclusive", security=stock.security)
                with connect_mysql(stock.db) as connection:
                    repository = RuntimeRepository(connection, stock)
                    with training_locks(repository, stock):
                        row["training"] = train_from_sql(repository, stock, DAY, stock.now(), activate=True)
                row["status"] = "MODEL_PUBLISHED"
                log.emit("MODEL_PUBLISHED", "Updated model verified and activated", security=stock.security, model_path=row["training"]["model_path"], training_rows=row["training"]["training_rows"])
            except Exception as exc:
                row.update(status="TRAINING_FAILED", message=str(exc), error_type=type(exc).__name__)
                log.failure("SQL_RF_TRAINING_FAILED", exc, security=stock.security)
            write_report(directory, results, audit)
    audit.update(after=prediction_counts(system, DAY))
    audit["unchanged"] = audit["before"] == audit["after"]
    write_report(directory, results, audit)
    log.summary(results)
    return 0 if audit["unchanged"] and all(row["status"] == "MODEL_PUBLISHED" for row in results) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/system.yaml"))
    parser.add_argument("--approved-report", type=Path, required=True)
    args = parser.parse_args()
    system = SystemConfig(args.config)
    previous = json.loads(args.approved_report.read_text(encoding="utf-8"))
    approved = {row["security"]: row["repair"]["excluded_event_ids"] for row in previous["results"]}
    for stock in system.enabled():
        if not os.environ.get(stock.db.password_env):
            os.environ[stock.db.password_env] = getpass.getpass("MySQL password: ")
    log = RunLog(system, "training")
    try:
        return run(system, log, approved)
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
