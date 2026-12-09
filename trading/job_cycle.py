"""Immediate starred publication before durable original-model jobs."""
from copy import deepcopy
from trading.latency import record,span
from pathlib import Path
import json

import pandas as pd

from momentum_common.event_sources import detection_config
from momentum_common.models import verify_calculation_contract
from production.model_artifacts import load_model
from production.database.event_identity import DuplicateConfirmation
from production.security_identity import artifact_key
from production.realtime.live_events import (TRACKING_SLOT, select_live_events,
    expire_before_publication, mark_published)
from production.realtime.delayed_prediction import (prediction_due_at,
    prediction_session_open, refresh_prediction_prices)
from trading.shared_cycle import publish_profile
from trading.overlapping_events import merge_saved_event

RECOVERY_KEY = '_deferred_prediction_jobs_v1'


def descriptor(stock, bundle, event):
    return dict(security_key=stock.security, model_id=bundle[1]['model_id'],
                predict_after=prediction_due_at(event, stock).isoformat())


def empty_results(profiles):
    return {stock.security:dict(security=stock.security, status='COMPLETED', events=0,
        predictions=0, pending_prediction_delay=0, imputed_predictions=0) for stock in profiles}


def enqueue_saved(jobs, source, event, descriptors, observed):
    with source.transaction():
        for value in descriptors:
            row = dict(value, predict_after=pd.Timestamp(value['predict_after']).to_pydatetime())
            jobs.enqueue(row, event, observed)


def stop_event(jobs, source, stock, ready, event, observed, exc, result, on_error):
    result.update(status='FAILED', message=str(exc))
    on_error(stock, exc)
    row = descriptor(stock, ready[stock.security], event) if stock.security in ready else dict(
        security_key=stock.security, model_id='UNAVAILABLE', predict_after=observed)
    row['predict_after'] = pd.Timestamp(row['predict_after']).to_pydatetime()
    try:
        with source.transaction():
            jobs.enqueue(row,event,observed,status='FAILED',error=str(exc))
    except Exception as storage_error:
        on_error(stock, storage_error)


def accept_immediate(source, owner, profiles, repositories, ready, jobs, selected,
                     minutes, now, observed, results, on_error, books=None):
    queued = []
    changed = 0
    immediate = [stock for stock in profiles if stock.security.endswith('**') or stock.raw.get('prediction_delay_minutes',2) == 0]
    originals = [stock for stock in profiles if stock not in immediate]
    for event in selected.events:
        if expire_before_publication(selected.state,event,owner,observed):
            selected.expired += 1
            continue
        deferred = [descriptor(stock,ready[stock.security],event)
                    for stock in originals if stock.security in ready]
        try:
            record('OUTLIER_SAVE_REQUEST',event=event)
            with source.transaction():
                saved = merge_saved_event(source, event, books) if books is not None else event
                revision,updated,_ = source.save_event(saved,observed,'sql_jobs_source_v1')
            record('OUTLIER_COMMITTED',event_id=saved.get('event_id'),revision=revision,updated=updated)
            if saved['event_id'] != event['event_id']:
                changed += int(updated)
                record('OUTLIER_MERGED', event_id=saved['event_id'], merged_event_id=event['event_id'])
                mark_published(selected.state,event)
                continue
            event = saved
        except DuplicateConfirmation as duplicate:
            entry = selected.state['tracked'][str(int(event['event_id']))]
            entry.update(phase='EXPIRED', duplicate_of=duplicate.owner_id,
                         suppression_reason='DUPLICATE_CONFIRMATION')
            entry.pop('event', None)
            selected.newly_confirmed = max(0, selected.newly_confirmed - 1)
            for row in results.values():
                row['duplicate_confirmation_events'] = row.get('duplicate_confirmation_events', 0) + 1
            continue
        changed += int(updated)
        success = True
        for stock in immediate:
            row = results[stock.security]
            row['events'] += 1
            try:
                if stock.security not in ready:
                    raise ValueError('Immediate model is unavailable. Deferred job was not scheduled')
                if stock.raw.get('prediction_delay_minutes',0) != 0:
                    raise ValueError('Immediate publication requires prediction_delay_minutes=0')
                snapshot = dict(event, **{RECOVERY_KEY:deferred, 'outlier_saved_at':max(observed,owner.now()).isoformat()})
                predicted,missing = publish_profile(repositories[stock.security],stock,
                    ready[stock.security],snapshot,revision,minutes,now,observed)
                row['predictions'] += predicted
                row['imputed_predictions'] += missing
            except Exception as exc:
                stop_event(jobs,source,stock,ready,event,observed,exc,row,on_error)
                success = False
                break
        # No jobs-table reads or writes precede a successful immediate prediction.
        if success:
            queued.append((event,deferred))
        mark_published(selected.state,event)
    # Publish every new immediate signal before working on the deferred queue.
    for event,deferred in queued:
        enqueue_saved(jobs,source,event,deferred,observed)
    return changed


def reconcile_jobs(jobs, source, profiles, now):
    """Recover the crash gap after starred commit, without scanning old Outliers."""
    allowed = {stock.security for stock in profiles if not stock.security.endswith('**') and stock.raw.get('prediction_delay_minutes',2)>0}
    for star in profiles:
        if not star.security.endswith('**') and star.raw.get('prediction_delay_minutes',2)>0:
            continue
        slot = f'jobs_recovered:{now.date()}:{star.security}'
        checkpoint = source.get_state(slot) or 0
        for prediction_id,value in jobs.snapshots(star,now.date(),checkpoint):
            event = json.loads(value) if isinstance(value,str) else value
            if not isinstance(event,dict) or RECOVERY_KEY not in event:
                source.put_state(slot,prediction_id,now)
                continue
            if pd.Timestamp(event['target_date']).date() != now.date():
                continue
            descriptors = [item for item in event[RECOVERY_KEY] if item.get('security_key') in allowed]
            enqueue_saved(jobs,source,event,descriptors,now)
            source.put_state(slot,prediction_id,now)


def job_bundle(stock, job, ready, cache):
    key = (stock.security,job['model_id'])
    if key in cache:
        return cache[key]
    current = ready.get(stock.security)
    if current and current[1]['model_id'] == job['model_id']:
        bundle = current
    else:
        directory = Path(stock.raw['model_root']).resolve()/artifact_key(stock.security)
        path = (directory/str(job['model_id'])/'model.joblib').resolve()
        if path.parent.parent != directory:
            raise ValueError('Job model_id is not a safe model directory')
        bundle = load_model(path)
    _,metadata,settings = bundle
    if metadata['model_id']!=job['model_id'] or metadata['security']!=stock.security:
        raise ValueError('Queued job model identity differs from its immutable bundle')
    if settings.features!=stock.rf.features or settings.target!=stock.rf.target:
        raise ValueError('Queued model features or target differ from the current profile')
    provenance = metadata.get('provenance', {})
    last = provenance.get('last_date') or provenance.get('actual_last_date')
    if last is None and provenance.get('window_end_exclusive'):
        last = pd.Timestamp(provenance['window_end_exclusive']) - pd.Timedelta(days=1)
    if last is not None and pd.Timestamp(last).date() >= pd.Timestamp(job['target_date']).date():
        raise ValueError('Queued prediction requires a model trained before the event date')
    verify_calculation_contract(metadata,stock)
    cache[key] = bundle
    return bundle


def fail_job(jobs, source, job, now, error):
    with source.transaction():
        jobs.finish(job,now,error=error)


def execute_jobs(jobs, source, owner, profiles, repositories, ready, minutes, now,
                 results, cache, on_error):
    by_key = {stock.security:stock for stock in profiles}
    for job in jobs.pending(now.date()):
        stock = by_key.get(job['security_key'])
        if stock is None or stock.security.endswith('**'):
            fail_job(jobs,source,job,now,'Profile disabled or not a deferred original-model task')
            continue
        row = results[stock.security]
        if pd.Timestamp(job['target_date']).date()!=now.date() or not prediction_session_open(stock,now):
            fail_job(jobs,source,job,now,'The live prediction session for this job has ended')
            row['expired_unpublished_events'] = row.get('expired_unpublished_events',0)+1
            continue
        if pd.Timestamp(now)<pd.Timestamp(job['predict_after']):
            row['pending_prediction_delay'] += 1
            continue
        row['events'] += 1
        repository = repositories[stock.security]
        try:
            event = source.event(job['target_date'],job['event_id'])
            if pd.Timestamp(now) < prediction_due_at(event, stock):
                row['events'] -= 1
                row['pending_prediction_delay'] += 1
                continue
            if repository.has_prediction(event):
                with repository.transaction():
                    jobs.finish(job,now)
                continue
            bundle = job_bundle(stock,job,ready,cache)
            event = refresh_prediction_prices(event,minutes,detection_config(owner),now)
            with source.transaction():
                revision,_,_ = source.save_event(event,now,'sql_jobs_source_v1')
            predicted,missing = publish_profile(repository,stock,bundle,event,revision,
                minutes,now,now,on_saved=lambda:jobs.finish(job,now))
            row['predictions'] += predicted
            row['imputed_predictions'] += missing
        except Exception as exc:
            row.update(status='FAILED',message=str(exc))
            on_error(stock,exc)
            try:
                fail_job(jobs,source,job,now,str(exc))
            except Exception as storage_error:
                on_error(stock,storage_error)


def dispatch_sql_events(source, owner, profiles, repositories, ready, jobs, minutes,
                        candidates, now, session, on_error, model_cache=None, event_clock=None, selection=None, books=None):
    observed = max(now,owner.now())
    record("TRACKING_BEFORE", state=deepcopy(source.get_state(TRACKING_SLOT)), candidates=candidates, asof=now, observed=observed)
    selected = selection if selection is not None else select_live_events(
        source.get_state(TRACKING_SLOT), candidates if owner.during_market(now) else [],
        owner,now,observed,session)
    record("TRACKING_SELECTION", state=deepcopy(selected.state), selected_events=selected.events, initialized=selected.initialized, ignored=selected.ignored_history, expired=selected.expired)
    if event_clock is not None:
        with span('EXACT_EVENT_CLOCK',events=len(selected.events)):
            selected.events = event_clock(selected.events)
        for event in selected.events:
            selected.state["tracked"][str(int(event["event_id"]))]["event"] = deepcopy(event)
    results = empty_results(profiles)
    changed = accept_immediate(source,owner,profiles,repositories,ready,jobs,selected,
                               minutes,now,observed,results,on_error,books)
    # RAM tracking suppresses historical publication. Durable SQL jobs handle restarts.
    record("TRACKING_AFTER_PUBLICATION", state=deepcopy(selected.state), results=results)
    source.put_state(TRACKING_SLOT,selected.state,observed)
    with span('JOB_RECOVERY'):
        reconcile_jobs(jobs,source,profiles,now)
    with span('DEFERRED_JOBS'):
        execute_jobs(jobs,source,owner,profiles,repositories,ready,minutes,now,results,
                     model_cache if model_cache is not None else {},on_error)
    duplicates = max((row.get('duplicate_confirmation_events', 0) for row in results.values()), default=0)
    return dict(security=owner.security,status='INITIALIZED' if selected.initialized else 'COMPLETED',
        events=len(selected.events)-duplicates,changed=changed,newly_confirmed_events=selected.newly_confirmed,
        ignored_historical_events=selected.ignored_history,expired_unpublished_events=selected.expired,
        duplicate_confirmation_events=duplicates,
        pending_confirmation=sum(entry['phase']=='OPEN' for entry in selected.state['tracked'].values()),
        predictions=sum(row['predictions'] for row in results.values()),profiles=list(results.values()))
