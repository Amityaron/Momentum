"""Complete Stage enrichment on the same snapshot that confirmed the event."""
import pandas as pd

from production.realtime.deals_detector import detect
from production.realtime.event_clock import stamp_event_ends
from production.realtime.processor import add_price_features, provisional_events
from production.realtime.live_events import TRACKING_SLOT, select_live_events
from production.security_identity import tag_events
from trading.latency import record, span


def complete_event_cycle(worker, source, pair, config, now):
    owner = worker.owner
    with span('DEALS_DETECTION'):
        minutes, candidates = detect(pair['deals'], config, now)
    selected = select_live_events(source.get_state(TRACKING_SLOT),
                                  candidates if owner.during_market(now) else [],
                                  owner, now, max(now, owner.now()), worker.tracking_session)
    if selected.events:
        confirmed_at = max(now, owner.now())
        identities = [event['event_id'] for event in selected.events]
        record('EVENT_STAGE_REQUEST', event_ids=identities, event_confirm_time=confirmed_at)
        with span('EVENT_STAGE', event_ids=identities):
            minutes = worker.processor.enrich_selected(
                pair['books'], pair['deals'], minutes, config, now, selected.events)
            enriched = add_price_features(provisional_events(minutes, config, now), minutes, config, now)
            by_id = {event['event_id']: event for event in enriched}
            events = []
            for event in selected.events:
                result = by_id.get(event['event_id'])
                if (result is None or result['event_status'] != 'CONFIRMED'
                        or result['event_confirm_time'] != event['event_confirm_time']):
                    raise ValueError(f"Stage and Deals detection disagree for event {event['event_id']}")
                events.append(result)
        with span('EXACT_EVENT_CLOCK', events=len(events)):
            stamped = stamp_event_ends(tag_events(events, owner.security), pair['deals'],
                                       minutes, config, now)
            selected.events = [
                dict(event, event_confirm_source_time=event['event_confirm_time'],
                     event_end_source_time=event['event_end'],
                     event_confirm_time=confirmed_at,
                     event_end=max(pd.Timestamp(event['event_start']), pd.Timestamp(confirmed_at)))
                for event in stamped
            ]
        record('EVENT_STAGE_READY', event_ids=identities)
    return minutes, candidates, selected
