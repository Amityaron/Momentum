"""RF model persistence and report exports, separate from calculations."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn

from production.rf_dataset import RFSettings
from production.rf_evaluation import confusion_html
from production.artifact_io import write_json, file_sha256


def versions() -> dict:
    return {"python": platform.python_version(), "sklearn": sklearn.__version__, "joblib": joblib.__version__, "numpy": np.__version__, "pandas": pd.__version__}


def settings_from_dict(values: dict) -> RFSettings:
    values = dict(values)
    values["features"] = tuple(values["features"])
    if isinstance(values.get("class_weight"), dict):
        values["class_weight"] = {int(key): value for key, value in values["class_weight"].items()}
    return RFSettings(**values)


def save_model(model, settings: RFSettings, security: str, model_id: str, directory: Path, provenance: dict) -> dict:
    path = directory / "model.joblib"
    with path.open("xb") as stream:
        joblib.dump(model, stream, compress=3)
    metadata = {"schema_version": 1, "model_id": model_id, "security": security, "settings": asdict(settings), "created_at": datetime.now(timezone.utc).isoformat(), "versions": versions(), "model_sha256": file_sha256(path), "model_path": str(path.resolve()), "evaluation_scope": "IN_SAMPLE", "live_ready": False, "provenance": provenance}
    write_json(directory / "model_metadata.json", metadata)
    return metadata


def load_model(path: Path):
    metadata = json.loads((path.parent / "model_metadata.json").read_text(encoding="utf-8"))
    if metadata["schema_version"] != 1 or file_sha256(path) != metadata["model_sha256"]:
        raise ValueError("Model bundle schema or content hash mismatch")
    if metadata["versions"] != versions():
        raise ValueError("Model runtime versions differ from the training environment")
    settings = settings_from_dict(metadata["settings"])
    # Load only this application's generated, verified model bundles.
    model = joblib.load(path)
    if list(model.feature_names_in_) != list(settings.features):
        raise ValueError("Model feature order differs from metadata")
    return model, metadata, settings


def export_evaluation(directory: Path, evaluation: dict) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    for name, frame in (("confusion_matrix_counts", evaluation["counts"]), ("confusion_matrix_normalized", evaluation["normalized"]), ("classification_report", evaluation["report"])):
        frame.to_csv(directory / f"{name}.csv", mode="x")
    write_json(directory / "metrics.json", {"evaluation_scope": "IN_SAMPLE", **evaluation["metrics"]})
    with (directory / "confusion_matrix.html").open("x", encoding="utf-8") as stream:
        stream.write(confusion_html(evaluation))
