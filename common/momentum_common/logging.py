"""Thread-safe operator and diagnostic JSON logs, with secret redaction."""
from datetime import datetime, timedelta
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import traceback
from uuid import uuid4


class RunLog:
    def __init__(self, config, project):
        self.run_id, self.project, self.zone = uuid4().hex, project, config.zone
        self.directory = config.paths["logs"] / project
        self.directory.mkdir(parents=True, exist_ok=True)
        cutoff = datetime.now().timestamp() - config.service["log_retention_days"] * 86400
        for path in self.directory.glob("run_*.jsonl*"):
            if path.stat().st_mtime < cutoff:
                path.unlink()
        self.logger = logging.getLogger(f"momentum.{project}.{self.run_id}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        for path in (self.directory / f"run_{self.run_id}.jsonl", self.directory / "latest.jsonl"):
            handler = RotatingFileHandler(path, maxBytes=10_000_000, backupCount=5, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(message)s"))
            self.logger.addHandler(handler)
        self.logger.addHandler(logging.StreamHandler())

    def emit(self, code, message, *, security=None, stage="service", level="INFO", **values):
        record = dict(time=datetime.now(self.zone).isoformat(), level=level, project=self.project,
                      run_id=self.run_id, security=security, stage=stage, code=code, message=message, **values)
        text = json.dumps(record, ensure_ascii=False, default=str)
        for key, value in os.environ.items():
            if "PASSWORD" in key.upper() and value:
                text = text.replace(value, "[REDACTED]")
        self.logger.log(getattr(logging, level), text)

    def failure(self, code, exception, security=None, stage="service"):
        self.emit(code, str(exception), security=security, stage=stage, level="ERROR",
                  error_type=type(exception).__name__, traceback=traceback.format_exc())

    def summary(self, results):
        path = self.directory / f"summary_{self.run_id}.json"
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        self.emit("RUN_FINISHED", "Run summary saved", summary_path=str(path), results=results)

    def close(self):
        if hasattr(self, "_latency_handler"):
            self._latency_handler.close()
        for handler in list(self.logger.handlers):
            handler.close()
            self.logger.removeHandler(handler)


def configuration_failure(project, exception):
    from momentum_common.config import ROOT
    from uuid import uuid4
    from zoneinfo import ZoneInfo
    record = dict(time=datetime.now(ZoneInfo("Asia/Jerusalem")).isoformat(),level="ERROR",project=project,
                  run_id=uuid4().hex,security=None,stage="config",code="CONFIG_INVALID",message=str(exception))
    text=json.dumps(record,ensure_ascii=False)
    for key,value in os.environ.items():
        if "PASSWORD" in key.upper() and value:
            text=text.replace(value,"[REDACTED]")
    try:
        directory=ROOT / "logs" / project
        directory.mkdir(parents=True,exist_ok=True)
        with (directory / "latest.jsonl").open("a",encoding="utf-8") as handle:
            handle.write(text+"\n")
    except OSError:
        pass
    return text
