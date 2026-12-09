"""Auditable source-date counts, separate from dates with labelled RF events."""
from datetime import timedelta
import json


def save_coverage_report(directory, stock, coverage, start, end, *, eligible_dates=None, event_dates=None):
    requested = coverage.loc[coverage["date"].ge(str(start)) & coverage["date"].lt(str(end)) & coverage["expected"]].copy()
    books = requested["books"].gt(0)
    deals = requested["deals"].gt(0)
    available = sorted(requested.loc[books & deals, "date"].tolist())
    report = dict(security=stock.security, window_start=str(start), window_end_inclusive=str(end-timedelta(days=1)),
                  expected_days=len(requested), books_days=int(books.sum()), deals_days=int(deals.sum()),
                  both_sources_days=len(available), missing_source_days=int((~(books & deals)).sum()),
                  available_dates=available, eligible_minute_days=None, event_days=None,
                  source_completeness="DATE_PRESENCE_ONLY_INTRADAY_COMPLETENESS_UNVERIFIED",
                  missing_dates=requested.loc[~(books & deals), ["date","csv_books","sql_books","books","deals"]].to_dict("records"))
    if eligible_dates is not None:
        report.update(eligible_minute_days=len(eligible_dates), eligible_dates=eligible_dates,
                      source_ready_but_excluded_dates=sorted(set(available)-set(eligible_dates)))
    if event_dates is not None:
        report.update(event_days=len(event_dates), event_dates=event_dates)
    directory.mkdir(parents=True, exist_ok=True)
    (directory/"coverage_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
