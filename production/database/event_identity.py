"""First persisted event owns a source security and confirmation timestamp."""
import pandas as pd


class DuplicateConfirmation(ValueError):
    def __init__(self, security, confirmation, event_id, owner_id):
        self.security = security
        self.confirmation = confirmation
        self.event_id = int(event_id)
        self.owner_id = int(owner_id)
        super().__init__(
            f"Confirmation already belongs to event {owner_id} for {security} at {confirmation}. "
            f"Event {event_id} was not written"
        )


def confirmation_owner(repository, event):
    confirmation = event.get("event_confirm_minute", event.get("p_t_requested_time"))
    if confirmation is None or pd.isna(confirmation):
        confirmation = event.get("event_confirm_time")
    if confirmation is None or pd.isna(confirmation):
        return None
    with repository.connection.cursor() as cursor:
        cursor.execute(
            f"SELECT event_id FROM {repository.config.table('outliers')} "
            "WHERE security_key=%s AND COALESCE(p_t_requested_time,event_confirm_time)=%s ORDER BY event_id FOR UPDATE",
            (repository.config.security, pd.Timestamp(confirmation).to_pydatetime()),
        )
        identities = [int(row[0]) for row in cursor.fetchall()]
    identity = int(event["event_id"])
    # Updates to an already stored identity remain allowed, including old data.
    if identity in identities:
        return identity
    return identities[0] if identities else None


def require_confirmation_owner(repository, event):
    owner = confirmation_owner(repository, event)
    if owner is not None and owner != int(event["event_id"]):
        raise DuplicateConfirmation(repository.config.security, event["event_confirm_time"], event["event_id"], owner)
