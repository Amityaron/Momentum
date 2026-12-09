"""Historical preparation with unchanged mathematical modules and resumable artifacts."""
from datetime import timedelta
import json

import pandas as pd

from momentum_common.sources import HistoryReader
from production.book_stage import calculate_book_stage
from production.minute_features import calculate_minute_features, filter_trading_hours
from production.stage_matcher import calculate_stage_features, join_stage_features
from training.checkpoints import label_with_checkpoints
from production.trend_windows import LabelSettings
from production.outliers import detect_outliers
from production.event_features import aggregate_event_areas, enrich_event_prices
from production.realtime.processor import outlier_settings
from production.services.labels import attach_targets
from production.calculation_settings import book_settings
from production.calculation_settings import minute_settings
from production.security_identity import tag_events
from production.database.event_identity import DuplicateConfirmation


def validate_coverage(stock, coverage, start, end, conflicts):
    if conflicts:
        raise ValueError("SOURCE_CONFLICT: historical Book IDs need review before training")
    requested = coverage.loc[coverage["date"].ge(str(start)) & coverage["date"].lt(str(end)) & coverage["expected"]]
    missing = requested.loc[requested["books"].eq(0) | requested["deals"].eq(0)]
    if not missing.empty and not stock.training["allow_partial_history"]:
        raise ValueError(f"SOURCE_GAP: {len(missing)} expected dates lack sources. Review coverage.csv and excluded_dates")
    return missing


def calculate_history(pair, stock, start, end, emit, excluded_dates=()):
    if any(frame.empty for frame in pair.values()):
        raise ValueError("SOURCE_GAP: no usable Books or Deals in the requested history")
    emit("BOOK_STAGE_STARTED", "Calculating historical Book Stage", stage="book_stage")
    classified = calculate_book_stage(pair["books"], book_settings(stock.calculations, stock.schedule))
    minutes_cfg = minute_settings(stock.calculations)
    minutes = calculate_minute_features(pair["deals"], minutes_cfg)
    eligible = filter_trading_hours(pair["deals"].loc[pair["deals"]["jumbo"].eq(0)], minutes_cfg)
    stages, _ = calculate_stage_features(eligible, classified)
    minutes = join_stage_features(minutes, stages)
    within = classified.loc[classified["created_at"].ge(pd.Timestamp(start)) & classified["created_at"].lt(pd.Timestamp(end))]
    unavailable = within.loc[~within["stage_ready"], "created_at"].dt.normalize().unique()
    if len(unavailable) and not stock.training["allow_partial_history"]:
        raise ValueError(f"SOURCE_GAP: Stage warmup unavailable on {list(map(str, unavailable[:10]))}")
    mask = (minutes.index >= pd.Timestamp(start)) & (minutes.index < pd.Timestamp(end))
    mask &= pd.Series(minutes.index.date, index=minutes.index).map(stock.historical_date).to_numpy()
    mask &= ~minutes.index.normalize().isin(unavailable)
    mask &= ~minutes.index.normalize().isin(pd.to_datetime(list(excluded_dates)))
    minutes = minutes.loc[mask].copy()
    emit("LABELS_STARTED", "Calculating Y and trend windows", stage="labels", minutes=len(minutes))
    minutes, windows, summary = label_with_checkpoints(minutes, LabelSettings(**stock.calculations["offline_y"]), stock.training_cache, emit)
    rows, _, _ = detect_outliers(minutes, outlier_settings(stock))
    events = enrich_event_prices(aggregate_event_areas(rows), rows, outlier_settings(stock))
    return minutes, events, windows, summary


def preparation_signature(stock):
    from production.database.repositories import payload_hash
    return payload_hash({"contract": stock.raw["calculation_contract"], "window": list(map(str,stock.training_window())),
        "csv_time": stock.csv_time, "identity": stock.book_identity, "warmup_days": stock.warmup_days,
        "allow_partial_history": stock.training["allow_partial_history"], "features": list(stock.rf.features),
        "files": [(str(path),path.stat().st_size,path.stat().st_mtime_ns) for path in stock.csv_paths]})


def bootstrap(repository, stock, directory, now, emit):
    start, end = stock.training_window()
    directory.mkdir(parents=True, exist_ok=True)
    pair, coverage, conflicts = HistoryReader(repository.connection, stock, emit).read(start - timedelta(days=stock.warmup_days), end)
    coverage.to_csv(directory / "coverage.csv", index=False)
    missing = validate_coverage(stock, coverage, start, end, conflicts)
    emit("COVERAGE_CHECKED", "Historical row union checked. Intraday source completeness is not certified", missing_dates=len(missing), coverage_path=str(directory / "coverage.csv"))
    from training.coverage import save_coverage_report
    save_coverage_report(directory, stock, coverage, start, end)
    minutes, events, windows, summary = calculate_history(pair, stock, start, end, emit, excluded_dates=missing["date"].tolist())
    events = tag_events(events, stock.security)
    eligible_dates = sorted(set(map(str, minutes.index.date)))
    save_coverage_report(directory, stock, coverage, start, end, eligible_dates=eligible_dates, event_dates=sorted(set(map(str, events["target_date"]))) if not events.empty else [])
    minutes.to_csv(directory / "minutes_with_y.csv")
    events.to_csv(directory / "outliers.csv", index=False)
    windows.to_csv(directory / "trend_windows.csv", index=False)
    summary.to_csv(directory / "label_summary.csv", index=False)
    if events.empty:
        raise ValueError("No historical Outliers were generated")
    saved_events = []
    duplicates = 0
    # Commit one date at a time. An interrupted run can safely repeat a date.
    rolling_stage = stock.calculations['stage'].get('history_mode') == 'rolling_trading'
    groups = list(events.groupby('target_date', sort=True))
    if rolling_stage:
        previous = repository.events(start, end)
        days = set(eligible_dates) | set(map(str, pd.to_datetime(previous['target_date']).dt.date)) if not previous.empty else set(eligible_dates)
        groups = [(day, events.loc[pd.to_datetime(events['target_date']).dt.date.eq(pd.Timestamp(day).date())].copy())
                  for day in sorted(days)]
    for day, day_events in groups:
        existing = repository.events(pd.Timestamp(day).date(), pd.Timestamp(day).date() + timedelta(days=1))
        if rolling_stage and not day_events.empty:
            from training.day_repair import preserve_event_identities
            records = day_events.to_dict('records')
            for event in records:
                anchor = pd.Timestamp(event['event_volume_time'])
                event['event_id'] = 1000000 + anchor.hour*60 + anchor.minute
            day_events = pd.DataFrame(preserve_event_identities(records, existing))
        for event in day_events.to_dict("records"):
            matches = existing.loc[existing["event_id"].eq(event["event_id"])] if not existing.empty else existing
            if not rolling_stage and not matches.empty and not pd.to_datetime(matches["event_start"]).eq(pd.Timestamp(event["event_start"])).all():
                raise ValueError(f"Historical event ID conflict on {day}, preserve existing SQL rows and review")
        labels = attach_targets(day_events, minutes, stock.rf) if not day_events.empty else []
        if rolling_stage:
            from training.day_repair import persist_repaired_day
            repaired = persist_repaired_day(repository, stock, pd.Timestamp(day).date(), day_events.to_dict('records'), labels, existing, now)
            duplicates += repaired['duplicate_confirmation_events']
            # Reconciliation excludes old rows without deleting or predicting them.
            current = repository.events(pd.Timestamp(day).date(), pd.Timestamp(day).date()+timedelta(days=1))
            current = current.loc[current['event_id'].astype(int).isin(repaired['accepted_event_ids'])]
            saved_events.extend(current.to_dict('records'))
            emit('HISTORY_DATE_SAVED', 'Rolling Stage Outliers rebuilt and old unmatched events excluded', stage='sql', date=str(day), events=len(current))
            continue
        accepted = []
        with repository.transaction():
            for event in day_events.to_dict("records"):
                event["event_status"] = "HISTORICAL"
                try:
                    repository.save_event(event, now, "legacy_full_dataset")
                except DuplicateConfirmation:
                    duplicates += 1
                    continue
                accepted.append(event)
            accepted_ids = {int(event["event_id"]) for event in accepted}
            repository.update_labels([row for row in labels if int(row["event_id"]) in accepted_ids], now)
        saved_events.extend(accepted)
        emit("HISTORY_DATE_SAVED", "Historical Outliers and labels saved", stage="sql", date=str(day), events=len(accepted), duplicate_confirmation_events=len(day_events)-len(accepted))
    pd.DataFrame(saved_events, columns=events.columns).to_csv(directory / "outliers.csv", index=False)
    result = dict(status="COMPLETED", preparation_signature=preparation_signature(stock), calculation_contract=stock.raw.get('calculation_contract'), window_start=str(start), window_end_exclusive=str(end), events=len(saved_events), generated_events=len(events), duplicate_confirmation_events=duplicates,
                  source_coverage="DATE_PRESENCE_ONLY_INTRADAY_COMPLETENESS_UNVERIFIED", missing_dates=len(missing), eligible_dates=eligible_dates, directory=str(directory))
    with repository.transaction():
        repository.put_state("historical_bootstrap", result, now)
    (directory / "bootstrap_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
