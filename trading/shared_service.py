"""One source worker per physical security, with independent model consumers."""
from datetime import timedelta
from time import sleep, perf_counter
from uuid import uuid4

import pandas as pd

from momentum_common.event_sources import event_groups, detection_config
from momentum_common.errors import failure_code
from momentum_common.models import ready_model
from momentum_common.sources import SnapshotCache
from production.database.repositories import RuntimeRepository
from production.database.live_repository import LiveRepository
from production.database.prediction_jobs import PredictionJobs
from trading.job_cycle import dispatch_sql_events
from trading.event_enrichment import complete_event_cycle
from production.mysql_connection import connect_mysql
from production.realtime.cached_processor import CachedSnapshotProcessor
from production.realtime.delayed_prediction import prediction_session_open, prediction_due_at
from production.realtime.prediction_inputs import prediction_inputs
from production.rf_model import predict_rf
from production.security_identity import tag_events
from trading.latency import traced_cycle,traced_connection,traced_lock,record,span
from trading.latency_evidence import evidence
from trading.scheduler import Scheduler
from production.realtime.event_clock import stamp_event_ends
from trading.source_health import current_day_sources
from trading.shared_cycle import dispatch_events


class SourceWorker:
    def __init__(self, owner, profiles, log):
        self.owner, self.profiles, self.log = owner, profiles, log
        self.session, self.bundles = None, {}
        self.tracking_session = uuid4().hex
        self.cache = self.new_cache()
        self.processor = CachedSnapshotProcessor()
        self.processor.trace_span = span
        self.source_memory, self.profile_memory = {}, {}
        self.job_models, self.jobs_checked = {}, False
        self.owner.raw['poll_seconds'] = min(stock.raw['poll_seconds'] for stock in profiles)

    def new_cache(self):
        return SnapshotCache(emit=lambda code, message, **values:
            self.log.emit(code, message, security=self.owner.security, **values))

    def failure(self, stock, exc):
        self.log.failure(failure_code(exc, 'CYCLE_FAILED'), exc,
                         security=stock.security, stage='trading')

    def models(self, repositories, now):
        if self.session != now.date():
            self.bundles = {}
            self.source_memory.clear()
            self.profile_memory.clear()
            self.job_models.clear()
            self.cache = self.new_cache()
            self.processor.reset()
            self.session = now.date()
            self.log.emit('LIVE_INITIALIZATION_STARTED', 'Loading one shared source history',
                security=self.owner.security, history_start=self.owner.source_history_start(now.date()).isoformat())
        for stock in self.profiles:
            if stock.security in self.bundles:
                continue
            try:
                bundle = ready_model(repositories[stock.security], stock)
                provenance = bundle[1].get('provenance', {})
                last = provenance.get('last_date') or provenance.get('actual_last_date')
                if last is None and provenance.get('window_end_exclusive'):
                    last = pd.Timestamp(provenance['window_end_exclusive']) - pd.Timedelta(days=1)
                if last is not None and pd.Timestamp(last).date() >= now.date():
                    raise ValueError('Live predictions require a model trained before the prediction date')
                self.bundles[stock.security] = bundle
                self.log.emit('SESSION_MODEL_PINNED', 'Model selected for this trading date',
                    security=stock.security, model_id=bundle[1]['model_id'], date=str(now.date()))
            except Exception as exc:
                self.failure(stock, exc)
        return self.bundles

    def preview(self, minutes, candidates, ready, now):
        results = []
        for stock in self.profiles:
            if stock.security not in ready:
                results.append(dict(security=stock.security, status='SKIPPED', predictions=0))
                continue
            events = [event for event in candidates if event.get('event_status')=='CONFIRMED'
                      and prediction_due_at(event, stock)<=now]
            model, metadata, settings = ready[stock.security]
            frame, missing = prediction_inputs(events, settings.features)
            values = predict_rf(model, frame, settings.features) if events else pd.DataFrame()
            results.append(dict(security=stock.security, status='PREVIEW_ONLY', events=len(events),
                predictions=len(events), imputed_predictions=missing,
                signals=values['RF_prediction'].value_counts().to_dict() if events else {}, sql_writes=0))
        return dict(security=self.owner.security, status='PREVIEW_ONLY', profiles=results, sql_writes=0)

    @traced_cycle
    def cycle(self, asof=None, preview=False):
        now = asof or self.owner.now()
        if not any(prediction_session_open(stock, now) for stock in self.profiles):
            return dict(security=self.owner.security, status='OUTSIDE_SESSION', profiles=[])
        with traced_connection(lambda: connect_mysql(self.owner.db)) as connection:
            sql_jobs = self.owner.raw.get('live_sql_jobs', False)
            if sql_jobs:
                source = LiveRepository(connection, self.owner, self.source_memory)
                repositories = {stock.security: LiveRepository(connection, stock,
                    self.profile_memory.setdefault(stock.security, {})) for stock in self.profiles}
                jobs = PredictionJobs(connection, self.owner)
                if not self.jobs_checked and not preview:
                    with span("JOBS_SCHEMA_VALIDATION"):
                        jobs.validate()
                    self.jobs_checked = True
            else:
                source = RuntimeRepository(connection, self.owner)
                repositories = {stock.security: RuntimeRepository(connection, stock) for stock in self.profiles}
            with span("MODEL_RESOLUTION"):
                ready = self.models(repositories, now)
            if not ready:
                return dict(security=self.owner.security, status='SKIPPED',
                    profiles=[dict(security=stock.security, status='SKIPPED', predictions=0, message='No ready model') for stock in self.profiles])
            with traced_lock(source.lock('live')):
                lower = self.owner.source_history_start(now.date())
                source_tick = perf_counter()
                with span('SOURCE_READ', asof=now):
                    pair = self.cache.read(connection, self.owner, lower, now + timedelta(microseconds=1))
                source_seconds = perf_counter()-source_tick
                health = current_day_sources(pair, now)
                if health['missing_sources']:
                    missing = ' and '.join(kind.capitalize() for kind in health['missing_sources'])
                    self.log.emit('TODAY_SOURCE_DATA_MISSING',
                        f"No {missing} data for {health['target_date']}. Check the source feed. This security is waiting without event or prediction writes",
                        security=self.owner.security, stage='sources', level='ERROR', **health)
                    return dict(security=self.owner.security, status='WAITING_FOR_TODAY_SOURCES',
                                profiles=[], source_query=self.cache.last_query,
                                source_read_seconds=source_seconds, **health)
                try:
                    config = detection_config(self.owner)
                    selection = None
                    processing_started = perf_counter()
                    if sql_jobs and not preview and type(self.processor) is CachedSnapshotProcessor:
                        minutes, candidates, selection = complete_event_cycle(self, source, pair, config, now)
                    else:
                        minutes, candidates = self.processor.calculate(pair['books'], pair['deals'], config, now)
                except ValueError as exc:
                    if str(exc).startswith(('Insufficient eligible Book history', 'No eligible Books')):
                        return dict(security=self.owner.security, status='WAITING_FOR_STAGE_HISTORY', reason=str(exc), profiles=[])
                    raise
                processing_seconds = perf_counter() - processing_started
                if selection is None and self.processor.stats.get('fallback'):
                    self.log.emit('FEATURE_CACHE_FALLBACK', 'Full snapshot calculation used after cache failure',
                        security=self.owner.security, level='WARNING', reason=self.processor.stats.get('fallback_reason'))
                candidates = tag_events(candidates, self.owner.security)
                if selection is None:
                    evidence(self, pair, minutes, candidates, config, now)
                if preview:
                    result = self.preview(minutes, candidates, ready, now)
                elif sql_jobs:
                    result = dispatch_sql_events(source, self.owner, self.profiles, repositories, ready,
                        jobs, minutes, candidates, now, self.tracking_session, self.failure, self.job_models,
                        event_clock=(lambda events: stamp_event_ends(events, pair["deals"], minutes,
                            config, now)) if selection is None else None, selection=selection, books=pair["books"])
                else:
                    result = dispatch_events(source, self.owner, self.profiles, repositories, ready,
                        minutes, candidates, now, self.tracking_session, self.failure)
                if selection is not None:
                    evidence(self, pair, minutes, candidates, config, now)
                result['source_query'] = self.cache.last_query
                result['source_read_seconds'] = source_seconds
                result['processing_cache'] = (self.processor.stats if selection is None else
                    {'path': 'deals_detection', 'stage_completed': bool(selection.events),
                     'timings': {'total_seconds': processing_seconds}})
                for row in result['profiles']:
                    if row['security'] not in ready:
                        row['status'] = 'SKIPPED'
                    else:
                        row['model_id'] = ready[row['security']][1]['model_id']
                return result


def run_shared_trading(system, log, *, once=False, preview=False, asof=None):
    workers = {owner.security: SourceWorker(owner, profiles, log) for owner, profiles in event_groups(system)}
    results = {}

    def cycle(owner):
        worker = workers[owner.security]
        try:
            result = worker.cycle(asof=asof, preview=preview)
            if result['status']=='INITIALIZED':
                log.emit('LIVE_INITIALIZED', 'Shared history initialized without replay', security=owner.security)
            if result.get('newly_confirmed_events'):
                log.emit('LIVE_EVENT_CONFIRMED', 'Shared source events confirmed', security=owner.security,
                         count=result['newly_confirmed_events'])
            log.emit('SOURCE_CYCLE_COMPLETED', 'Shared source detection cycle finished',
                     **{key:value for key,value in result.items() if key!='profiles'})
            for row in result['profiles']:
                if row.get('predictions'):
                    log.emit('LIVE_PREDICTION_PUBLISHED', 'Prediction saved for the shared event',
                             security=row['security'], count=row['predictions'])
                if row.get('pending_prediction_delay'):
                    log.emit('PREDICTION_WAITING_DELAY', 'Shared event waiting for prediction time',
                             security=row['security'], count=row['pending_prediction_delay'])
                if row.get('imputed_predictions'):
                    log.emit('LIVE_PREDICTION_IMPUTED', 'Prediction used fitted median imputation',
                             security=row['security'], count=row['imputed_predictions'])
                log.emit('CYCLE_COMPLETED', row.get('message', 'Shared source prediction cycle finished'),
                         **{key:value for key,value in row.items() if key!='message'},
                         source_query=result.get('source_query'))
                results[row['security']] = row
            return result
        except Exception as exc:
            worker.failure(owner, exc)
            row = dict(security=owner.security, status='FAILED', message=str(exc))
            results[owner.security] = row
            return row

    owners = [worker.owner for worker in workers.values()]
    if once:
        for owner in owners:
            cycle(owner)
        log.summary(list(results.values()))
        return int(any(row['status'] in {'FAILED','SKIPPED'} for row in results.values()))
    scheduler = Scheduler(owners, system.service['max_workers'])

    def completed(security, future, duration, interval):
        future.result()
        if duration > interval:
            log.emit('CYCLE_OVERRUN', 'Shared source cycle exceeded start interval',
                     security=security, level='WARNING', duration_seconds=duration, interval_seconds=interval)
    try:
        while True:
            scheduler.tick(cycle, completed)
            sleep(.25)
    except KeyboardInterrupt:
        log.emit('STOP_REQUESTED', 'Waiting for shared source cycles to finish')
    finally:
        scheduler.close(completed)
        log.summary(list(results.values()))
    return 0
