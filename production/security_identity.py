"""Separate source security numbers, SQL variant keys and Windows artifact names."""
from production.data_reader import normalize_security


def normalize_identity(value):
    text = str(value)
    suffix = "**" if text.endswith("**") else ""
    base = text[:-2] if suffix else text
    return normalize_security(base) + suffix


def source_security(value):
    identity = normalize_identity(value)
    return identity[:-2] if identity.endswith("**") else identity


def artifact_key(value):
    identity = normalize_identity(value)
    return identity[:-2] + "__starstar" if identity.endswith("**") else identity


def tag_events(events, identity):
    key = normalize_identity(identity)
    records = events.to_dict("records") if hasattr(events, "to_dict") else events
    for event in records:
        if event.get("security_key") is not None and source_security(event["security_key"]) != source_security(key):
            raise ValueError("Event source security does not match its variant")
    if hasattr(events, "to_dict"):
        result = events.copy()
        result["security_key"] = key
        return result
    return [dict(event, security_key=key) for event in records]
