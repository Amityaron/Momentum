"""Validate CSV values and append only new events to an existing MySQL table."""
import csv
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import hashlib
import math
from pathlib import Path

from production.data_reader import normalize_security
from production.event_features import EXPORT_COLUMNS
from production.mysql_connection import MySQLSettings, quote_identifier

KEYS = ("security_key", "target_date", "event_id")
INTEGER_BITS = {"tinyint": 8, "smallint": 16, "mediumint": 24, "int": 32, "bigint": 64}


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool
    column_type: str = ""
    max_length: int | None = None
    datetime_precision: int | None = None
    has_default: bool = False
    extra: str = ""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_upload_csv(path: Path, security: str) -> tuple[list[str], list[dict], bool]:
    security = normalize_security(security)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        if not columns or len(set(columns)) != len(columns):
            raise ValueError("CSV headers must be nonempty and unique")
        if unexpected := set(columns) - set(EXPORT_COLUMNS):
            raise ValueError(f"Unsupported CSV columns, none were discarded: {sorted(unexpected)}")
        if missing := {"target_date", "event_id", "event_start"} - set(columns):
            raise ValueError(f"Missing CSV event columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("CSV contains no events")
    injected = "security_key" not in columns
    if injected:
        columns.insert(0, "security_key")
    for number, row in enumerate(rows, 2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"CSV field count mismatch on line {number}")
        if injected:
            row["security_key"] = security
        if row["security_key"] != security:
            raise ValueError(f"CSV security mismatch on line {number}")
    return columns, rows, injected


def convert_value(raw, column: Column):
    if raw is None or raw == "":
        if not column.nullable:
            raise ValueError("NULL is not allowed")
        return None
    kind = column.data_type.lower()
    if kind in ("varchar", "char", "text", "mediumtext", "longtext"):
        if column.max_length is not None and len(raw) > column.max_length:
            raise ValueError("Text exceeds the target length")
        return raw
    if kind == "date":
        return date.fromisoformat(raw)
    if kind == "datetime":
        value = datetime.fromisoformat(raw)
        if value.tzinfo is not None:
            raise ValueError("Timezone-aware timestamps are not supported")
        # Reject precision loss rather than silently truncating milliseconds.
        fraction = raw.split(".", 1)[1] if "." in raw else ""
        precision = column.datetime_precision or 0
        if (len(fraction) > precision and any(char != "0" for char in fraction[precision:])):
            raise ValueError("Timestamp exceeds the target precision")
        return value
    if kind in INTEGER_BITS:
        number = Decimal({"True": "1", "False": "0"}.get(raw, raw))
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError("Expected a finite integer")
        bits = INTEGER_BITS[kind]
        unsigned = "unsigned" in column.column_type.lower()
        lower, upper = (0, 2 ** bits - 1) if unsigned else (-2 ** (bits - 1), 2 ** (bits - 1) - 1)
        if not lower <= number <= upper:
            raise ValueError("Integer exceeds the target range")
        result = int(number)
        if column.column_type.lower().startswith("tinyint(1)") and result not in (0, 1):
            raise ValueError("Boolean target requires zero or one")
        return result
    if kind == "double":
        number = float(raw)
        if not math.isfinite(number):
            raise ValueError("Nonfinite numeric values are not supported")
        return number
    raise ValueError(f"Unsupported target type: {kind}")


def prepare_rows(columns: list[str], rows: list[dict], schema: list[Column]) -> list[tuple]:
    by_name = {column.name: column for column in schema}
    if missing := set(columns) - set(by_name):
        raise ValueError(f"CSV columns absent from SQL table: {sorted(missing)}")
    for column in schema:
        if column.name in columns and ("GENERATED" in column.extra.upper() or "auto_increment" in column.extra.lower()):
            raise ValueError(f"Refusing explicit values for generated column: {column.name}")
        if column.name not in columns and not column.nullable and not column.has_default and "auto_increment" not in column.extra:
            raise ValueError(f"Missing required SQL column: {column.name}")
    positions = [columns.index(key) for key in KEYS]
    start_position = columns.index("event_start")
    seen, prepared = set(), []
    for line, source in enumerate(rows, 2):
        values = []
        for name in columns:
            try:
                values.append(convert_value(source[name], by_name[name]))
            except (ValueError, TypeError, InvalidOperation, OverflowError) as exc:
                raise ValueError(f"CSV line {line}, column {name}: {exc}") from None
        key = tuple(values[position] for position in positions)
        if any(value is None for value in key) or key[2] <= 0:
            raise ValueError(f"Invalid event identity on CSV line {line}")
        if values[start_position] is None or values[start_position].date() != key[1]:
            raise ValueError(f"Event date disagrees with event_start on CSV line {line}")
        if key in seen:
            raise ValueError(f"Duplicate event identity in CSV on line {line}")
        seen.add(key)
        prepared.append(tuple(values))
    return prepared


def inspect_table(cursor, settings: MySQLSettings) -> tuple[list[Column], dict]:
    params = (settings.database, settings.table)
    cursor.execute("SELECT ENGINE FROM information_schema.TABLES WHERE TABLE_SCHEMA=%s AND TABLE_NAME=%s AND TABLE_TYPE='BASE TABLE'", params)
    table = cursor.fetchone()
    if table is None:
        raise ValueError("The existing target base table was not found, no table was created")
    cursor.execute("SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE, COLUMN_TYPE, CHARACTER_MAXIMUM_LENGTH, DATETIME_PRECISION, COLUMN_DEFAULT, EXTRA FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=%s AND TABLE_NAME=%s ORDER BY ORDINAL_POSITION", params)
    schema = [Column(name, kind, nullable == "YES", full, length, precision, default is not None, extra or "") for name, kind, nullable, full, length, precision, default, extra in cursor.fetchall()]
    cursor.execute("SELECT INDEX_NAME, COLUMN_NAME, SUB_PART FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=%s AND TABLE_NAME=%s AND NON_UNIQUE=0 ORDER BY INDEX_NAME, SEQ_IN_INDEX", params)
    indexes = {}
    for name, column, prefix in cursor.fetchall():
        indexes.setdefault(name, []).append((column, prefix))
    unique_key = any(len(items) == len(KEYS) and {item[0] for item in items} == set(KEYS) and all(item[1] is None for item in items) for items in indexes.values())
    cursor.execute("SELECT COUNT(*) FROM information_schema.TRIGGERS WHERE EVENT_OBJECT_SCHEMA=%s AND EVENT_OBJECT_TABLE=%s", params)
    blockers = []
    if table[0] != "InnoDB":
        blockers.append("The table must use InnoDB for transactional writes")
    if cursor.fetchone()[0]:
        blockers.append("Target table triggers require review before writes")
    return schema, {"engine": table[0], "unique_event_key": unique_key, "concurrency_control": "UNIQUE_KEY" if unique_key else "INNODB_RANGE_LOCKS", "write_blockers": blockers}


def existing_rows(cursor, settings: MySQLSettings, columns: list[str], rows: list[tuple], *, lock_all: bool = False) -> dict:
    positions = [columns.index(key) for key in KEYS]
    result = {}
    selected = ", ".join(quote_identifier(column) for column in columns)
    key_sql = ", ".join(quote_identifier(key) for key in KEYS)
    if lock_all:
        # A full locking scan under REPEATABLE READ protects all existing rows
        # and insertion gaps, including an empty table, until commit/rollback.
        cursor.execute(f"SELECT {selected} FROM {settings.qualified_table} FOR UPDATE")
        for row in cursor.fetchall():
            key = tuple(row[position] for position in positions)
            if key in result:
                raise ValueError("Duplicate event identities already exist in the SQL table")
            result[key] = tuple(row)
        return result
    for start in range(0, len(rows), settings.batch_size):
        batch = rows[start:start + settings.batch_size]
        placeholders = ", ".join(["(%s, %s, %s)"] * len(batch))
        values = tuple(row[position] for row in batch for position in positions)
        cursor.execute(f"SELECT {selected} FROM {settings.qualified_table} WHERE ({key_sql}) IN ({placeholders})", values)
        for row in cursor.fetchall():
            key = tuple(row[position] for position in positions)
            if key in result:
                raise ValueError("Duplicate event identities already exist in the SQL table")
            result[key] = tuple(row)
    return result


def compare_rows(columns: list[str], rows: list[tuple], existing: dict) -> tuple[list[tuple], int, list[dict]]:
    positions = [columns.index(key) for key in KEYS]
    new, identical, conflicts = [], 0, []
    for row in rows:
        key = tuple(row[position] for position in positions)
        if key not in existing:
            new.append(row)
        elif row == existing[key]:
            identical += 1
        else:
            conflicts.append({"key": [str(value) for value in key], "columns": [name for name, left, right in zip(columns, row, existing[key]) if left != right]})
    return new, identical, conflicts


def upload_rows(connection, settings: MySQLSettings, columns: list[str], raw_rows: list[dict], *, commit: bool = False, before_commit=None) -> dict:
    """Default path uses a server-enforced read-only transaction and never inserts."""
    lock_name = "momentum_upload_" + hashlib.sha256(settings.qualified_table.encode()).hexdigest()[:40]
    locked = False
    try:
        with connection.cursor() as cursor:
            if commit:
                cursor.execute("SELECT GET_LOCK(%s, %s)", (lock_name, 10))
                locked = cursor.fetchone()[0] == 1
                if not locked:
                    raise RuntimeError("Another upload holds the target lock")
                cursor.execute("SET SESSION sql_mode = 'STRICT_ALL_TABLES,NO_ZERO_DATE,NO_ZERO_IN_DATE,ERROR_FOR_DIVISION_BY_ZERO,NO_ENGINE_SUBSTITUTION'")
                cursor.execute("SET SESSION lock_wait_timeout = 10")
                cursor.execute("SET SESSION innodb_lock_wait_timeout = 10")
                cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                cursor.execute("START TRANSACTION")
            else:
                cursor.execute("START TRANSACTION READ ONLY")
            schema, metadata = inspect_table(cursor, settings)
            rows = prepare_rows(columns, raw_rows, schema)
            if commit and metadata["write_blockers"]:
                raise ValueError("Upload blocked: " + ". ".join(metadata["write_blockers"]))
            locking_scan = commit and not metadata["unique_event_key"]
            existing = existing_rows(cursor, settings, columns, rows, lock_all=locking_scan)
            new, identical, conflicts = compare_rows(columns, rows, existing)
            report = {**metadata, "mode": "COMMIT" if commit else "CHECK_ONLY", "input_rows": len(rows), "new_rows": len(new), "identical_rows": identical, "conflict_rows": len(conflicts), "conflicts": conflicts[:20], "inserted_rows": 0, "ready_to_upload": not conflicts and not metadata["write_blockers"], "columns": columns}
            if not commit:
                return report
            if conflicts:
                raise ValueError(f"Upload blocked by {len(conflicts)} conflicting existing events, run check-only for details")
            statement = f"INSERT INTO {settings.qualified_table} ({', '.join(quote_identifier(name) for name in columns)}) VALUES ({', '.join(['%s'] * len(columns))})"
            for start in range(0, len(new), settings.batch_size):
                cursor.executemany(statement, new[start:start + settings.batch_size])
            verified = existing_rows(cursor, settings, columns, rows, lock_all=locking_scan)
            _, verified_count, mismatches = compare_rows(columns, rows, verified)
            if verified_count != len(rows) or mismatches:
                raise RuntimeError("Inserted values failed exact read-back verification")
            if before_commit:
                before_commit()
            connection.commit()
            report["inserted_rows"] = len(new)
            return report
    finally:
        connection.rollback()
        if locked:
            with connection.cursor() as cursor:
                cursor.execute("SELECT RELEASE_LOCK(%s)", (lock_name,))
