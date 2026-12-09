"""Label explicitly approved cancelled events while preserving their audit status."""
from datetime import timedelta
import pandas as pd
from production.database.state_events import event_slot
from production.services.labels import attach_targets, label_deals


def include_labelled_events(repository, labels, now):
    """Commit SQL labels and explicit training permission in the same transaction."""
    with repository.transaction():
        repository.update_labels(labels, now)
        for row in labels:
            slot = event_slot(row["target_date"], row["event_id"])
            metadata = repository.get_state(slot) or {}
            metadata.update(training_include_cancelled=True,
                            training_inclusion_reason="Explicit user approval on 2026-11-11",
                            training_inclusion_updated_at=now)
            repository.put_state(slot, metadata, now)


def label_approved_events(repository, config, day, identities, deals):
    events = repository.events(day, day + timedelta(days=1))
    selected = events.loc[events["event_id"].isin(identities)].copy()
    if len(selected) != len(set(identities)):
        raise ValueError("Approved event identities are missing or duplicated")
    if deals.empty:
        raise ValueError("Cannot label approved events without Deals")
    minutes = label_deals(deals, config)
    labels = attach_targets(selected, minutes, config.rf)
    if any(pd.isna(row["Y"]) or pd.isna(row["Y_hat"]) for row in labels):
        raise ValueError("Some approved events have no computable aggregate Y")
    include_labelled_events(repository, labels, config.now())
    return labels
