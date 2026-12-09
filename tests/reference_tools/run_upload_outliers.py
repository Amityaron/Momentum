"""Audited upload of an existing event CSV, with check-only as the default."""
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import yaml

from production.data_reader import normalize_security
from production.mysql_connection import connect_mysql, load_mysql_settings
from tests.reference_engine.outliers_upload import file_sha256, read_upload_csv, upload_rows

ROOT = Path(__file__).resolve().parents[2]


def absolute(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def run_upload_outliers(config_path: Path, db_config: Path, *, events: Path | None = None, security: str | None = None, commit: bool = False, expected_sha256: str | None = None, expected_rows: int | None = None, verify_before_commit=None) -> dict:
    config_path, db_config = absolute(config_path), absolute(db_config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    security = normalize_security(security or config["security"])
    path = absolute(events or Path(config["paths"]["reference_outliers"]))
    digest = file_sha256(path)
    columns, rows, injected = read_upload_csv(path, security)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Upload source differs from the pipeline artifact hash")
    if expected_rows is not None and len(rows) != expected_rows:
        raise ValueError("Upload source differs from the pipeline artifact row count")
    settings = load_mysql_settings(db_config)
    destination = ROOT / "reports" / "mysql_upload" / uuid4().hex
    destination.mkdir(parents=True, exist_ok=False)
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "source": str(path), "source_sha256": digest, "security": security, "security_key_added": injected, "database": settings.database, "table": settings.table, "status": "STARTED", "report_path": str(destination / "summary.json")}
    started = perf_counter()
    connection = None

    def verify_source():
        if file_sha256(path) != digest:
            raise RuntimeError("CSV changed during the operation")
        if verify_before_commit:
            verify_before_commit()

    try:
        connection = connect_mysql(settings)
        report.update(upload_rows(connection, settings, columns, rows, commit=commit, before_commit=verify_source))
        verify_source()
        report["status"] = "COMPLETED" if commit else "CHECKED"
        return report
    except Exception as exc:
        # Avoid persisting connector messages that can contain SQL values.
        report["status"] = "FAILED"
        report["error_type"] = type(exc).__name__
        raise
    finally:
        if connection is not None:
            connection.close()
        report["duration_seconds"] = perf_counter() - started
        (destination / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
