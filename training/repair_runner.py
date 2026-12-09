"""Explicit closed-day repair for selected stocks, then RF fitting from SQL Outliers."""
import argparse
from datetime import date
import getpass
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"common"))

from momentum_common.checks import check_stock
from momentum_common.config import SystemConfig
from momentum_common.logging import RunLog
from production.database.repositories import RuntimeRepository
from production.database.prediction_identity import prediction_scope
from production.mysql_connection import connect_mysql
from production.services.training import train_from_sql
from training.day_repair import repair_day
from training.day_repair_report import write_report
from training.policy import check_training_session,training_locks,check_training_window


def prediction_counts(system,day):
    stocks=system.enabled()
    with connect_mysql(stocks[0].db) as connection:
        with connection.cursor() as cursor:
            scopes=[prediction_scope(stock) for stock in stocks]
            predicate=" OR ".join(scope for scope,parameters in scopes)
            parameters=tuple(value for scope,values in scopes for value in values)
            cursor.execute(f"SELECT COUNT(*),MAX(prediction_id) FROM {stocks[0].table('predictions')} WHERE target_date=%s AND ({predicate})",(day,*parameters))
            count,maximum=cursor.fetchone()
        connection.rollback()
    return {"rows":int(count),"max_prediction_id":maximum}


def run(system,log,day):
    results=[]
    audit={"before":prediction_counts(system,day)}
    report=write_report(system,log.run_id,day,results,audit)
    log.emit("DAY_REPAIR_BATCH_STARTED","Repair all selected dates before starting any model training",date=str(day),report=str(report))
    for stock in system.enabled():
        row={"security":stock.security,"status":"REPAIR_FAILED"}
        emit=lambda code,message,**values:log.emit(code,message,security=stock.security,**values)
        try:
            check_training_session(stock,stock.now())
            check_training_window(stock,stock.now())
            start,end=stock.training_window()
            if not start<=day<end:
                raise ValueError("Repair date must be included in the configured SQL training window")
            with connect_mysql(stock.db) as connection:
                check_stock(connection,stock,require_model=False)
                repository=RuntimeRepository(connection,stock)
                with training_locks(repository,stock):
                    row["repair"]=repair_day(repository,stock,day,system.paths["reports"]/log.run_id/stock.security/"repair",emit)
            row["status"]="DAY_REPAIRED"
        except Exception as exc:
            log.failure("DAY_REPAIR_FAILED",exc,security=stock.security,stage="repair")
            row.update(error_type=type(exc).__name__,message=str(exc))
        results.append(row)
        write_report(system,log.run_id,day,results,audit)
    if all(row["status"]=="DAY_REPAIRED" for row in results):
        for stock,row in zip(system.enabled(),results):
            try:
                check_training_session(stock,stock.now())
                with connect_mysql(stock.db) as connection:
                    repository=RuntimeRepository(connection,stock)
                    with training_locks(repository,stock):
                        log.emit("SQL_RF_TRAINING_STARTED","Fitting RF from updated SQL Outliers only",security=stock.security)
                        row["training"]=train_from_sql(repository,stock,day,stock.now(),activate=True)
                row["status"]="MODEL_PUBLISHED"
                log.emit("MODEL_PUBLISHED","Updated SQL model verified and published",security=stock.security,model_path=row["training"]["model_path"],training_rows=row["training"]["training_rows"],training_dates=row["training"]["training_dates"])
            except Exception as exc:
                log.failure("SQL_RF_TRAINING_FAILED",exc,security=stock.security,stage="training")
                row.update(status="TRAINING_FAILED",error_type=type(exc).__name__,message=str(exc))
            write_report(system,log.run_id,day,results,audit)
    audit["after"]=prediction_counts(system,day)
    audit["unchanged"]=audit["before"]==audit["after"]
    if not audit["unchanged"]:
        log.emit("PREDICTION_AUDIT_CHANGED","Prediction table changed during this run, review concurrent writers",level="ERROR",audit=audit)
    write_report(system,log.run_id,day,results,audit)
    log.summary(results)
    return 0 if audit["unchanged"] and all(row["status"]=="MODEL_PUBLISHED" for row in results) else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--day",type=date.fromisoformat,required=True)
    args=parser.parse_args()
    system=SystemConfig(args.config)
    if not system.enabled(): raise ValueError("No selected securities")
    for stock in system.enabled():
        if not os.environ.get(stock.db.password_env):
            os.environ[stock.db.password_env]=getpass.getpass("MySQL password: ")
    log=RunLog(system,"training")
    try:
        return run(system,log,args.day)
    except KeyboardInterrupt:
        log.emit("STOPPED","Day repair interrupted, completed date transactions are preserved",level="WARNING")
        return 130
    except Exception as exc:
        log.failure("DAY_REPAIR_BATCH_FAILED",exc)
        return 1
    finally:
        log.close()


if __name__=="__main__":
    raise SystemExit(main())
