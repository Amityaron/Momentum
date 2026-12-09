"""Reviewable schema plans. DDL runs only through an explicit apply command."""
from production.event_features import EXPORT_COLUMNS, TIME_COLUMNS
from production.mysql_connection import quote_identifier

EXTRA_COLUMNS = {
    "Y": "SMALLINT NULL",
    "Y_hat_at_p_t_plus_2": "SMALLINT NULL",
    "event_revision": "BIGINT NOT NULL DEFAULT 1",
    "event_status": "VARCHAR(16) NOT NULL DEFAULT 'HISTORICAL'",
    "feature_policy": "VARCHAR(64) NOT NULL DEFAULT 'legacy_full_dataset'",
    "features_observed_at": "DATETIME(6) NULL",
    "feature_values_json": "JSON NULL",
    "event_payload_hash": "CHAR(64) NULL",
    "labels_status": "VARCHAR(32) NOT NULL DEFAULT 'PENDING'",
    "labels_updated_at": "DATETIME(6) NULL",
    "rf_target_requested_time": "DATETIME(3) NULL",
    "rf_target_actual_time": "DATETIME(3) NULL",
}


def event_column_type(name):
    if name == "security_key":
        return "VARCHAR(64) NOT NULL"
    if name == "target_date":
        return "DATE NOT NULL"
    if name == "event_id":
        return "BIGINT NOT NULL"
    if name in TIME_COLUMNS:
        return "DATETIME(3) NULL"
    if name == "event_relation":
        return "VARCHAR(100) NULL"
    if name in {"move_outlier_reason_first", "stage_dummy_signal_first"}:
        return "VARCHAR(500) NULL"
    if name in {"Y_agg", "Y_hat"}:
        return "SMALLINT NULL"
    if name.endswith("_or") or name.startswith("dummy_") or name == "Stage_has_any_dummy":
        return "TINYINT(1) NULL"
    if name in {"rows_in_event_area", "Stage_dummy_count", "deal_count_min", "deal_count_max"}:
        return "BIGINT NULL"
    return "DOUBLE NULL"


def schema_plan(connection, config):
    statements = []
    state_mode = config.raw.get("outlier_metadata_storage") == "state"
    with connection.cursor() as cursor:
        placeholders = ",".join(["%s"] * len(config.tables))
        cursor.execute(f"SELECT TABLE_NAME, COLUMN_NAME FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=%s AND TABLE_NAME IN ({placeholders})", (config.db.database, *config.tables.values()))
        existing = {}
        for table, column in cursor.fetchall():
            existing.setdefault(table, set()).add(column)
        event_columns = {name: event_column_type(name) for name in EXPORT_COLUMNS} | EXTRA_COLUMNS
        if state_mode:
            event_columns = {name: kind for name, kind in event_columns.items() if name not in EXTRA_COLUMNS and name not in {"stage_dummy_outlier_or", "stage_dummy_signal_first"}}
        outliers = config.table("outliers")
        if config.tables["outliers"] not in existing:
            fields = ", ".join(f"{quote_identifier(name)} {kind}" for name, kind in event_columns.items())
            statements.append(f"CREATE TABLE {outliers} ({fields}, UNIQUE KEY momentum_event_key (security_key,target_date,event_id)) ENGINE=InnoDB")
        else:
            for name, kind in event_columns.items():
                if name not in existing[config.tables["outliers"]]:
                    if state_mode:
                        raise ValueError(f"Existing Outliers lacks required data column {name}. No ALTER is performed in state mode")
                    statements.append(f"ALTER TABLE {outliers} ADD COLUMN {quote_identifier(name)} {kind}")
            cursor.execute("SELECT INDEX_NAME, COLUMN_NAME FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=%s AND TABLE_NAME=%s AND NON_UNIQUE=0 AND SUB_PART IS NULL ORDER BY INDEX_NAME,SEQ_IN_INDEX", (config.db.database, config.tables["outliers"]))
            indexes = {}
            for name, column in cursor.fetchall():
                indexes.setdefault(name, []).append(column)
            if not any(len(columns) == 3 and set(columns) == {"security_key", "target_date", "event_id"} for columns in indexes.values()):
                scope = " WHERE security_key=%s" if state_mode and getattr(config, "security", None) else ""
                owner = getattr(config, "event_config", config)
                parameters = (owner.security,) if scope else ()
                cursor.execute(f"SELECT COUNT(*) FROM (SELECT security_key,target_date,event_id FROM {outliers}{scope} GROUP BY security_key,target_date,event_id HAVING COUNT(*)>1) AS duplicates", parameters)
                if cursor.fetchone()[0]:
                    raise ValueError("Existing Outliers duplicates must be reviewed before schema preparation")
                if not state_mode:
                    statements.append(f"ALTER TABLE {outliers} ADD UNIQUE KEY momentum_event_key (security_key,target_date,event_id)")
        if config.tables["predictions"] not in existing:
            statements.append(f"CREATE TABLE {config.table('predictions')} (prediction_id BIGINT AUTO_INCREMENT PRIMARY KEY, security_key VARCHAR(64) NOT NULL, target_date DATE NOT NULL, event_id BIGINT NOT NULL, event_revision BIGINT NOT NULL, model_id VARCHAR(64) NOT NULL, prediction_time DATETIME(6) NOT NULL, `signal` SMALLINT NOT NULL, probability_minus_2 DOUBLE NOT NULL, probability_0 DOUBLE NOT NULL, probability_2 DOUBLE NOT NULL, feature_values_json JSON NOT NULL, event_snapshot_json JSON NULL, feature_policy VARCHAR(64) NOT NULL, no_2_minutes TINYINT NOT NULL DEFAULT 0, status VARCHAR(16) NOT NULL DEFAULT 'ACTIVE', UNIQUE KEY prediction_identity (security_key,target_date,event_id,no_2_minutes)) ENGINE=InnoDB")
        elif "event_snapshot_json" not in existing[config.tables["predictions"]]:
            if state_mode:
                raise ValueError("Predictions lacks event_snapshot_json. No ALTER is performed in state mode")
            statements.append(f"ALTER TABLE {config.table('predictions')} ADD COLUMN event_snapshot_json JSON NULL")
        if config.raw.get("shared_outliers") and config.tables["predictions"] in existing:
            if "no_2_minutes" not in existing[config.tables["predictions"]]:
                raise ValueError("Predictions lacks no_2_minutes. No schema changes are performed")
        if config.raw.get("state_backend") != "excel" and config.tables["state"] not in existing:
            statements.append(f"CREATE TABLE {config.table('state')} (security_key VARCHAR(64) NOT NULL, slot VARCHAR(100) NOT NULL, value_json JSON NOT NULL, updated_at DATETIME(6) NOT NULL, PRIMARY KEY(security_key,slot)) ENGINE=InnoDB")
    connection.rollback()
    return statements


def apply_schema(connection, statements):
    """DDL commits implicitly. Report each completed statement if one fails."""
    applied = []
    try:
        with connection.cursor() as cursor:
            for statement in statements:
                cursor.execute(statement)
                applied.append(statement)
        return applied
    except Exception as exc:
        code = exc.args[0] if exc.args and isinstance(exc.args[0], int) else "unknown"
        raise RuntimeError(f"Schema application stopped after {len(applied)} statements, database error code {code}. Reinspect schema before retrying") from exc
