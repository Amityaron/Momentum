"""SQL prediction identity, with an explicit flag for immediate unstarred models."""
from production.security_identity import normalize_identity, source_security


def logical_identity(value):
    return normalize_identity(value if isinstance(value,str) else value.security)


def prediction_flag(value):
    logical = logical_identity(value)
    raw = getattr(value, 'raw', {})
    if 'prediction_sql_flag' in raw:
        return raw['prediction_sql_flag']
    return int(logical.endswith('**'))


def prediction_scope(value):
    """Read normalized rows while keeping removed historical profiles separate."""
    logical = logical_identity(value)
    physical = source_security(logical)
    if prediction_flag(value):
        if not logical.endswith('**'):
            return ("(security_key=%s AND no_2_minutes=1 AND "
                    "JSON_UNQUOTE(JSON_EXTRACT(event_snapshot_json,'$.model_security_key'))=%s)",
                    (physical,logical))
        return "((security_key=%s AND no_2_minutes=1) OR security_key=%s)", (physical,logical)
    return "(security_key=%s AND COALESCE(no_2_minutes,0)=0)", (physical,)
