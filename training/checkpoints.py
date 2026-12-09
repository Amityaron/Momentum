"""Restart long offline labeling at the last verified daily calculation."""
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from production.generate_y import generate_offline_y
from production.database.repositories import payload_hash
from production.excel_state import atomic_json


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def label_with_checkpoints(minutes, settings, cache_root, emit):
    from dataclasses import asdict
    from production.runtime.config import ROOT
    from production.model_artifacts import versions
    mathematics = {name:digest_file(ROOT / "production" / name) for name in ("generate_y.py","label_tail.py","trend_windows.py")}
    signature = payload_hash(dict(settings=asdict(settings), math=mathematics, versions=versions(),
        inputs=hashlib.sha256(pd.util.hash_pandas_object(minutes,index=True).values.tobytes()).hexdigest()))
    directory = Path(cache_root) / signature
    directory.mkdir(parents=True,exist_ok=True)
    parts, windows, summaries = [], [], []
    for day, frame in minutes.groupby(minutes.index.normalize(),sort=True):
        path = directory / f"{day.date()}.joblib"
        checksum = path.with_suffix(".json")
        if path.exists() and checksum.exists():
            if digest_file(path) != json.loads(checksum.read_text())["sha256"]:
                raise ValueError(f"Label checkpoint checksum mismatch: {path}")
            result, selected, summary = joblib.load(path)
            emit("LABEL_CHECKPOINT_REUSED", "Verified offline day reused", stage="labels", date=str(day.date()))
        else:
            emit("LABEL_DAY_STARTED", "Calculating offline day", stage="labels", date=str(day.date()))
            result, selected, summary = generate_offline_y(frame,settings)
            temporary = path.with_suffix(".tmp")
            joblib.dump((result,selected,summary),temporary,compress=3)
            temporary.replace(path)
            atomic_json(checksum,{"sha256":digest_file(path)})
            emit("LABEL_DAY_COMPLETED", "Offline day checkpoint saved", stage="labels", date=str(day.date()))
        parts.append(result)
        if not selected.empty:
            windows.append(selected)
        summaries.append(summary)
    if not parts:
        raise ValueError("No eligible minute history after source and Stage coverage checks")
    return pd.concat(parts).sort_index(), pd.concat(windows,ignore_index=True) if windows else pd.DataFrame(), pd.concat(summaries,ignore_index=True)
