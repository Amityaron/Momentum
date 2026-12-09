"""Label saved SQL events without rebuilding Books, Stage or annual history."""
from datetime import datetime, timedelta
import json
from production.database.readers import read_source
from production.database.repositories import clean
from production.services.labels import complete_day_labels


def sql_event_check(repository, stock):
    start, end = stock.training_window()
    events = repository.events(start, end)
    repository.connection.rollback()
    return dict(status="SQL_OUTLIERS_CHECKED", sql_event_rows=len(events), sql_writes=0)


def complete_sql_labels(repository, stock, now, directory, emit):
    start, end = stock.training_window()
    days = sql_label_days(stock, now)
    if any(not start <= day < end for day in days):
        raise ValueError("The label date is outside the SQL training window. Update training.end_date to include it")
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    for day in days:
        existing = repository.events(day, day + timedelta(days=1))
        repository.connection.rollback()
        destination = directory / str(day)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "before.json").write_text(json.dumps(clean(existing.to_dict("records")),indent=2,ensure_ascii=False),encoding="utf-8")
        if existing.empty:
            result = dict(date=str(day), events=0, labelled=0, missing_targets=0,
                          missing_Y_agg=0, missing_Y_hat=0, status="NO_SQL_EVENTS")
        else:
            emit("SQL_LABEL_DAY_STARTED", "Calculating Y from one closed day's Deals for existing SQL Outliers", stage="labels", date=str(day), events=len(existing))
            lower = datetime.combine(day, datetime.min.time())
            deals = read_source(repository.connection, stock, "deals", lower, lower + timedelta(days=1))
            repository.connection.rollback()
            result = dict(date=str(day), **complete_day_labels(repository,stock,day,deals,now))
            saved = repository.events(day, day + timedelta(days=1))
            repository.connection.rollback()
            result.update(missing_Y_agg=int(saved["Y_agg"].isna().sum()),
                          missing_Y_hat=int(saved["Y_hat"].isna().sum()), status="LABELS_COMPLETED")
            (destination / "after.json").write_text(json.dumps(clean(saved.to_dict("records")),indent=2,ensure_ascii=False),encoding="utf-8")
            if result["missing_Y_agg"] or result["missing_Y_hat"]:
                raise ValueError(f"SQL Y values remain missing for {day}. The previous active model is retained")
        results.append(result)
        (destination / "summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        emit("LABELS_COMPLETED", "Existing SQL event labels checked without annual preparation", stage="labels", **result)
    return results


def sql_label_days(stock, now):
    """Use the latest closed day inside the explicit RF training window."""
    days = stock.label_days(now)
    start, end = stock.training_window()
    if stock.training.get("override_label_start") or all(start <= day < end for day in days):
        return days
    day = min(days[-1], end - timedelta(days=1))
    while day >= start:
        if stock.can_close(day, now):
            return [day]
        day -= timedelta(days=1)
    raise ValueError("No closed label date exists inside the SQL training window")
