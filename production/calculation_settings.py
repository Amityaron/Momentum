"""Map validated calculation settings to the existing mathematical dataclasses."""
from production.book_stage import BookStageSettings
from production.minute_features import MinuteSettings
from production.stage_clock import TradingClockSettings

def book_settings(config: dict, schedule: dict | None = None) -> BookStageSettings:
    values, session = config["stage"], config["trading_session"]
    if values["priority"] != ["W", "B", "A", "N"]:
        raise ValueError("Only the approved W > B > A > N priority is implemented")
    calendar_values = {name: session[name] for name in (
        "rule_change_date", "before_start", "before_end", "after_start", "after_end", "friday_start", "friday_end")}
    calendar_values.update(before_weekdays=tuple(session['before_weekdays']), after_weekdays=tuple(session['after_weekdays']))
    if schedule is not None:
        calendar_values.update(after_start=schedule['open'], after_end=schedule['close'],
                               friday_start=schedule['open'], friday_end=schedule['friday_close'],
                               excluded_dates=tuple(schedule['excluded_dates']))
    return BookStageSettings(
        history_mode=values.get('history_mode','legacy_blocks'), rolling_minutes=values.get('rolling_minutes',120),
        calendar=TradingClockSettings(**calendar_values),
        history_days=values.get("historical_days",3), prediction_hours=values.get("prediction_hours",2),
        prediction_day_start=values["prediction_day_start"], book_after=session["book_after"],
        active_phase=session["book_phase"], active_status=session["book_status"],
        distance_quantile=values["distance_quantile"], distance_hat_quantile=values["distance_hat_quantile"],
        interval_amounts=tuple(values["interval_amounts"]),
    )


def minute_settings(config: dict) -> MinuteSettings:
    session = config["trading_session"]
    names = ("rule_change_date", "before_weekdays", "before_start", "before_end", "after_weekdays", "after_start", "after_end", "friday_start", "friday_end")
    values = {name: tuple(session[name]) if name.endswith("weekdays") else str(session[name]) for name in names}
    return MinuteSettings(**values, **config["minute"])
