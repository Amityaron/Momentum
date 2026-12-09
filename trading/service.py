"""All configured stocks share one live service and retain per-session models."""
from datetime import datetime
from time import sleep
from uuid import uuid4

from momentum_common.checks import check_stock
from momentum_common.errors import failure_code
from momentum_common.models import PinnedModel, ready_model
from momentum_common.sources import SnapshotCache
from production.database.repositories import RuntimeRepository
from production.mysql_connection import connect_mysql
from production.services.live import confirmed_events, live_cycle
from trading.scheduler import Scheduler
from production.security_identity import tag_events
from production.realtime.delayed_prediction import prediction_due_at, prediction_session_open


class StockWorker:
    def __init__(self, stock, log):
        self.stock, self.log = stock, log
        self.tracking_session = uuid4().hex
        self.cache, self.session, self.bundle = self.new_cache(), None, None

    def new_cache(self):
        return SnapshotCache(emit=lambda code,message,**values: self.log.emit(code,message,security=self.stock.security,**values))

    def cycle(self, asof=None, preview=False):
        stock = self.stock
        now = asof or stock.now()
        if not stock.during_market(now) and (preview or not prediction_session_open(stock, now)):
            return dict(security=stock.security, status="OUTSIDE_SESSION")
        with connect_mysql(stock.db) as connection:
            repository = RuntimeRepository(connection, stock)
            if self.session != now.date():
                self.bundle = None
                self.bundle = ready_model(repository, stock)
                compatibility = self.bundle[1].get("runtime_compatibility", {})
                if compatibility.get("authorized_changes"):
                    code = "MODEL_HISTORY_WINDOW_CHANGED" if compatibility["authorized_changes"] == ["history_days"] else "MODEL_RUNTIME_WINDOW_CHANGED"
                    self.log.emit(code, compatibility["warning"], security=stock.security,
                                  level="WARNING", model_id=self.bundle[1]["model_id"], runtime_compatibility=compatibility)
                self.session = now.date()
                self.cache = self.new_cache()
                self.log.emit("SESSION_MODEL_PINNED", "Model selected for this trading date", security=stock.security, model_id=self.bundle[1]["model_id"], date=str(self.session))
                if not preview:
                    self.log.emit("LIVE_INITIALIZATION_STARTED", "Loading source history without historical signal publication", security=stock.security,
                                  history_start=stock.source_history_start(now.date()).isoformat(), asof=now.isoformat())
            registry = PinnedModel(self.bundle)
            if preview:
                from datetime import timedelta
                from production.realtime.processor import process_snapshot
                from production.realtime.prediction_inputs import prediction_inputs
                from production.rf_model import predict_rf
                import pandas as pd
                lower = stock.source_history_start(now.date())
                pair = self.cache.read(connection, stock, lower, now + timedelta(microseconds=1))
                if any(frame.empty for frame in pair.values()):
                    return dict(security=stock.security, status="WAITING_FOR_SOURCES", sql_writes=0)
                minutes, candidates = process_snapshot(pair["books"], pair["deals"], stock, now)
                confirmed = confirmed_events(tag_events(candidates, stock.security))
                events = [event for event in confirmed if prediction_due_at(event, stock) <= now]
                frame, imputed = prediction_inputs(events, self.bundle[2].features)
                values = predict_rf(self.bundle[0], frame, self.bundle[2].features) if events else pd.DataFrame()
                result = dict(status="PREVIEW_ONLY", security=stock.security, events=len(events), pending_confirmation=len(candidates)-len(confirmed), predictions=len(events),
                              pending_price_inputs=0, pending_prediction_delay=len(confirmed)-len(events), imputed_predictions=imputed, sql_writes=0,
                              signals=values["RF_prediction"].value_counts().to_dict() if events else {})
            else:
                result = live_cycle(repository, stock, now, registry, source_reader=self.cache.read, tracking_session=self.tracking_session)
            result["source_query"] = self.cache.last_query
            return result


def run_trading(system, log, *, check=False, once=False, preview=False, asof=None):
    stocks = system.enabled()
    if not check and stocks and all(stock.raw.get("shared_outliers") for stock in stocks):
        from trading.shared_service import run_shared_trading
        return run_shared_trading(system, log, once=once, preview=preview, asof=asof)
    if check:
        results = []
        for stock in stocks:
            try:
                with connect_mysql(stock.db) as connection:
                    results.append(check_stock(connection, stock, require_model=True))
            except Exception as exc:
                code=failure_code(exc,"CHECK_FAILED")
                log.failure(code, exc, security=stock.security, stage="check")
                results.append(dict(security=stock.security, status="SKIPPED" if code=="MODEL_NOT_READY" else "FAILED", message=str(exc), sql_writes=0))
        log.summary(results)
        return 1 if any(row["status"] in {"SKIPPED","FAILED"} for row in results) else 0
    workers = {stock.security: StockWorker(stock, log) for stock in stocks}
    results = []

    def cycle(stock):
        try:
            result = workers[stock.security].cycle(asof=asof, preview=preview)
            if result.get("status") == "INITIALIZED":
                log.emit("LIVE_INITIALIZED", "History initialized without replay. Previously saved pending events may resume", security=stock.security, ignored_historical_events=result.get("ignored_historical_events", 0))
            if result.get("newly_confirmed_events"):
                log.emit("LIVE_EVENT_CONFIRMED", "Live Volume candidates confirmed", security=stock.security, count=result["newly_confirmed_events"])
            if result.get("expired_unpublished_events"):
                log.emit("LIVE_EVENT_WINDOW_CLOSED", "Unpublished events closed at the configured forward confirmation window", security=stock.security, count=result["expired_unpublished_events"])
            if result.get("predictions"):
                log.emit("LIVE_PREDICTION_PUBLISHED", "First prediction saved for live events", security=stock.security, count=result["predictions"])
            if result.get("pending_prediction_delay"):
                log.emit("PREDICTION_WAITING_DELAY", "Confirmed events waiting for their configured prediction time", security=stock.security, count=result["pending_prediction_delay"])
            if result.get("imputed_predictions"):
                log.emit("LIVE_PREDICTION_IMPUTED", "Predictions used the model fitted imputer for unavailable inputs", security=stock.security, count=result["imputed_predictions"])
            log.emit("CYCLE_COMPLETED", "Trading cycle finished", security=stock.security, **{key:value for key,value in result.items() if key!="security"})
            return result
        except Exception as exc:
            message = str(exc)
            code = failure_code(exc,"CYCLE_FAILED")
            log.failure(code, exc, security=stock.security, stage="trading")
            return dict(security=stock.security, status="SKIPPED" if code=="MODEL_NOT_READY" else "FAILED", message=message)

    if once:
        # Sequential once mode makes diagnostics and SQL replay easy to inspect.
        results = [cycle(stock) for stock in stocks]
        log.summary(results)
        return 1 if any(row["status"] in {"FAILED", "SKIPPED"} for row in results) else 0
    scheduler = Scheduler(stocks, system.service["max_workers"])
    def completed(security, future, duration, interval):
        result = future.result()
        if duration > interval:
            log.emit("CYCLE_OVERRUN", "Cycle exceeded configured start interval", security=security, level="WARNING", duration_seconds=duration, interval_seconds=interval)
        results[:] = [row for row in results if row["security"] != security] + [result]
    try:
        while True:
            scheduler.tick(cycle, completed)
            sleep(.25)
    except KeyboardInterrupt:
        log.emit("STOP_REQUESTED", "Waiting for active cycles to finish")
    finally:
        scheduler.close(completed)
        log.summary(results)
    return 0
