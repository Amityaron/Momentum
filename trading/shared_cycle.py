"""Persist one source event, then publish independent restart-safe predictions."""
from copy import deepcopy
from trading.latency import span,record

import pandas as pd

from production.database.repositories import clean
from production.realtime.delayed_prediction import (DELAYED_POLICY, prediction_due_at,
    prediction_session_open, refresh_prediction_prices)
from production.realtime.live_events import (TRACKING_SLOT, select_live_events,
    expire_before_publication, mark_published)
from production.realtime.prediction_inputs import IMMEDIATE_POLICY, prediction_inputs
from production.rf_model import predict_rf
from momentum_common.event_sources import detection_config


def retain_events(repository, config, profiles, ready, minutes, candidates, now, observed, session):
    """Commit source rows before either model runs. Startup still suppresses replay."""
    with repository.transaction():
        selected = select_live_events(repository.get_state(TRACKING_SLOT),
            candidates if config.during_market(now) else [], config, now, observed, session)
        changed = 0
        for event in selected.events:
            if expire_before_publication(selected.state, event, config, observed):
                selected.expired += 1
                continue
            entry = selected.state['tracked'][str(int(event['event_id']))]
            if 'profiles' not in entry:
                revision, updated, _ = repository.save_event(event, observed, 'shared_source_event_v1')
                changed += int(updated)
                entry.update(event=deepcopy(event), event_revision=revision,
                             profiles=[stock.security for stock in profiles if stock.security in ready],
                             published=[])
            entry['phase'] = 'WAITING_PREDICTION'
            source_due = prediction_due_at(event, config)
            if not entry.get('source_price_refreshed') and pd.Timestamp(now) >= source_due:
                refreshed = refresh_prediction_prices(event, minutes, detection_config(config), now)
                revision, updated, _ = repository.save_event(refreshed, observed, 'shared_source_event_v1')
                changed += int(updated)
                entry.update(event=deepcopy(refreshed), event_revision=revision, source_price_refreshed=True)
            if not entry['profiles'] and entry.get('source_price_refreshed'):
                mark_published(selected.state, event)
        repository.put_state(TRACKING_SLOT, selected.state, observed)
    return selected, changed


def publish_profile(repository, config, bundle, event, revision, minutes, now, observed, on_saved=None):
    """A prediction transaction never inserts or updates an Outliers row."""
    policy = DELAYED_POLICY if config.raw.get('prediction_delay_minutes', 2) else IMMEDIATE_POLICY
    if config.raw.get('prediction_delay_minutes', 2):
        event = refresh_prediction_prices(event, minutes, config, now)
    event = dict(event, security_key=config.security, source_security=config.source_security)
    model, metadata, settings = bundle
    missing_columns = set(settings.features) - set(event)
    if missing_columns:
        raise ValueError(f"Configured live features are not calculated: {sorted(missing_columns)}")
    record("PREDICTION_INPUT", model_security=config.security, model_id=metadata.get("model_id"), event=event, features=settings.features)
    with span("PREDICTION_PREPARATION", model_security=config.security, event_id=event.get("event_id")):
        frame, missing = prediction_inputs([event], settings.features)
    with span("RF_INFERENCE", model_security=config.security, event_id=event.get("event_id")):
        values = predict_rf(model, frame, settings.features).iloc[0]
    features = {name: clean(event.get(name)) for name in settings.features}
    with repository.transaction():
        repository.lock_source_event(event)
        if repository.has_prediction(event):
            if on_saved:
                on_saved()
            return 0, 0
        saved = repository.save_prediction(event, revision, features, values, metadata,
                                          max(observed, config.now()), policy)
        if not saved and not repository.has_prediction(event):
            raise RuntimeError('Prediction could not be committed for the source event')
        if on_saved:
            on_saved()
    record("PREDICTION_COMMITTED", model_security=config.security, event_id=event.get("event_id"), saved=bool(saved), values=values.to_dict())
    return int(saved), missing if saved else 0


def dispatch_events(source, config, profiles, repositories, ready, minutes, candidates,
                    now, session, on_error):
    observed = max(now, config.now())
    selected, changed = retain_events(source, config, profiles, ready, minutes, candidates, now, observed, session)
    results = {stock.security: dict(security=stock.security, status='COMPLETED', events=0,
               predictions=0, pending_prediction_delay=0, imputed_predictions=0) for stock in profiles}
    by_key = {stock.security: stock for stock in profiles}
    for entry in selected.state['tracked'].values():
        if entry['phase'] != 'WAITING_PREDICTION':
            continue
        event = entry['event']
        for key in entry['profiles']:
            if key in entry['published'] or key not in by_key:
                continue
            stock = by_key[key]
            result = results[key]
            result['events'] += 1
            if not prediction_session_open(stock, now):
                entry['published'].append(key)
                result['expired_unpublished_events'] = result.get('expired_unpublished_events', 0) + 1
                continue
            if key not in ready:
                result['status'] = 'MODEL_NOT_READY'
                continue
            if pd.Timestamp(now) < prediction_due_at(event, stock):
                result['pending_prediction_delay'] += 1
                continue
            try:
                repository = repositories[key]
                if repository.has_prediction(event):
                    entry['published'].append(key)
                    continue
                predicted, imputed = publish_profile(repository, stock, ready[key], event,
                    entry['event_revision'], minutes, now, observed)
                result['predictions'] += predicted
                result['imputed_predictions'] += imputed
                entry['published'].append(key)
            except Exception as exc:
                result.update(status='FAILED', message=str(exc))
                on_error(stock, exc)
        if set(entry['profiles']).issubset(entry['published']) and entry.get('source_price_refreshed'):
            mark_published(selected.state, event)
    with source.transaction():
        source.put_state(TRACKING_SLOT, selected.state, observed)
    return dict(security=config.security, status='INITIALIZED' if selected.initialized else 'COMPLETED',
        events=len(selected.events), changed=changed, newly_confirmed_events=selected.newly_confirmed,
        ignored_historical_events=selected.ignored_history, expired_unpublished_events=selected.expired,
        pending_confirmation=sum(item['phase']=='OPEN' for item in selected.state['tracked'].values()),
        predictions=sum(row['predictions'] for row in results.values()), profiles=list(results.values()))
