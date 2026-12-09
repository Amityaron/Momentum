"""Stable operator error codes independent of raw exception class wording."""

def failure_code(exception, default):
    message = str(exception)
    for code in ("SOURCE_CONFLICT", "SOURCE_GAP", "DB_READ_FAILED"):
        if code in message:
            return code
    if "MySQL connection failed" in message or "Insufficient eligible" in message or "No eligible Books" in message:
        return "DB_READ_FAILED" if "MySQL connection" in message else "SOURCE_GAP"
    if "Excel" in message:
        return "EXCEL_LOCKED"
    if type(exception).__module__.startswith("pymysql"):
        return "DB_READ_FAILED" if default == "CHECK_FAILED" else "DB_WRITE_FAILED"
    if default != "TRAINING_FAILED" and "model" in message.lower():
        return "MODEL_NOT_READY"
    return default
