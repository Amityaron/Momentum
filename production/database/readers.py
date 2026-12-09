"""Bounded SQL snapshots with explicit source-column mapping and strict validation."""
from pathlib import Path

import pandas as pd

from production.data_reader import BOOK_NUMERIC, DEAL_NUMERIC, _validate
from production.mysql_connection import quote_identifier


def source_columns(cursor, config, kind):
    source = config.sources[kind]
    cursor.execute("SELECT COLUMN_NAME FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=%s AND TABLE_NAME=%s ORDER BY ORDINAL_POSITION", (config.db.database, source.table))
    return [row[0] for row in cursor.fetchall()]


def inspect_sources(connection, config):
    result = {}
    with connection.cursor() as cursor:
        for kind in ("books", "deals"):
            columns = source_columns(cursor, config, kind)
            source = config.sources[kind]
            required = {source.id_column, source.security_column, source.time_column, *source.aliases.values()}
            normal = set(BOOK_NUMERIC if kind == "books" else DEAL_NUMERIC)
            if kind == "books":
                normal |= {"trading_phase", "security_status"}
            required |= {source.aliases.get(name, name) for name in normal}
            result[kind] = {"table": source.table, "columns": columns, "missing_mapping_columns": sorted(required - set(columns))}
    connection.rollback()
    return result


def read_source(connection, config, kind, start, end):
    """Read [start, end). Rescanning handles late inserts without ID-order assumptions."""
    source = config.sources[kind]
    table = f"{quote_identifier(config.db.database)}.{quote_identifier(source.table)}"
    security = quote_identifier(source.security_column)
    timestamp = quote_identifier(source.time_column)
    identity = quote_identifier(source.id_column)
    with connection.cursor() as cursor:
        cursor.execute(f"SELECT * FROM {table} WHERE {security}=%s AND {timestamp}>=%s AND {timestamp}<%s ORDER BY {timestamp}, {identity} LIMIT %s", (source.source_security(config.security), start, end, config.raw["max_source_rows"] + 1))
        columns = [item[0] for item in cursor.description]
        rows = []
        while batch := cursor.fetchmany(2000):
            rows.extend(batch)
            if len(rows) > config.raw["max_source_rows"]:
                raise ValueError("Source snapshot exceeds max_source_rows, nothing was truncated")
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        return frame
    required_numeric = BOOK_NUMERIC if kind == "books" else DEAL_NUMERIC
    security_name = "security_number" if kind == "books" else "security"
    mapping = {"id": source.id_column, "created_at": source.time_column, security_name: source.security_column, **source.aliases}
    required = {"id", "created_at", security_name, *required_numeric}
    if kind == "books":
        required |= {"trading_phase", "security_status"}
    normalized = pd.DataFrame(index=frame.index)
    for name in required:
        original = mapping.get(name, name)
        if original not in frame:
            raise ValueError(f"SQL {kind} lacks column {original}, configure an explicit alias for {name}")
        normalized[name] = frame[original].map(lambda value: "" if pd.isna(value) else str(value)).astype("string")
    result = _validate(normalized, Path(f"sql_{source.table}"), security_name, required_numeric)
    if kind == "deals" and "created_at" in frame and source.time_column != "created_at":
        # Preserve the approved exact clock separately from minute feature time.
        result["source_event_at"] = pd.to_datetime(frame["created_at"], errors="coerce")
    if kind == "books" and "created_at" in frame:
        result["book_created_at"] = pd.to_datetime(frame["created_at"], errors="coerce")
    if not result["security_key"].eq(getattr(config, "source_security", config.security)).all():
        raise ValueError("SQL source returned a different security")
    return result.sort_values("created_at", kind="stable").reset_index(drop=True)


def read_pair(connection, config, start, end):
    try:
        with connection.cursor() as cursor:
            cursor.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY")
        return {kind: read_source(connection, config, kind, start, end) for kind in ("books", "deals")}
    finally:
        connection.rollback()
