"""Database-backed active model pointer with verified local immutable bundles."""
from pathlib import Path
import pandas as pd

from production.model_artifacts import load_model
from production.runtime.config import resolve


class ModelRegistry:
    def __init__(self, repository, config):
        self.repository, self.config = repository, config
        self.cached = None
        self.signature = None

    def active(self):
        if self.config.raw.get("active_model_file"):
            from production.model_pointer import read_pointer
            pointer = read_pointer(self.config)
        else:
            pointer = self.repository.get_state("active_model")
        path = resolve(pointer["path"]) if pointer else resolve(self.config.raw["initial_model"]) if self.config.raw.get("initial_model") else None
        if path is None or not path.is_file():
            return None
        metadata_path = path.parent / "model_metadata.json"
        signature = (str(path), path.stat().st_mtime_ns, metadata_path.stat().st_mtime_ns)
        if self.signature != signature:
            self.cached = load_model(path)
            self.signature = signature
        _, metadata, settings = self.cached
        if metadata["security"] != self.config.security or (settings.features != self.config.rf.features or settings.target != self.config.rf.target):
            raise ValueError("Active model security/features differ from runtime configuration, train a matching model")
        return self.cached

    def activate(self, path, now, allow_older=False):
        with self.repository.lock("activation"):
            return self._activate(path, now, allow_older)

    def _activate(self, path, now, allow_older):
        path = Path(path).resolve()
        _, metadata, settings = load_model(path)
        if metadata["security"] != self.config.security or (settings.features != self.config.rf.features or settings.target != self.config.rf.target):
            raise ValueError("Cannot activate a model with different security/features")
        if self.config.raw.get("active_model_file"):
            from production.model_pointer import read_pointer
            previous = read_pointer(self.config)
        else:
            previous = self.repository.get_state("active_model")
        if previous and not allow_older:
            _, old_metadata, _ = load_model(resolve(previous["path"]))
            old_end = old_metadata.get("provenance", {}).get("window_end_exclusive")
            new_end = metadata.get("provenance", {}).get("window_end_exclusive")
            if old_end and new_end and pd.Timestamp(new_end) < pd.Timestamp(old_end):
                raise ValueError("Automatic activation cannot replace a newer training window with an older one")
        if self.config.raw.get("active_model_file"):
            from production.model_pointer import write_pointer
            write_pointer(self.config, {"path": str(path), "model_id": metadata["model_id"],
                          "window_end_exclusive": metadata.get("provenance", {}).get("window_end_exclusive")}, previous)
            self.cached, self.signature = None, None
            return metadata["model_id"]
        with self.repository.transaction():
            self.repository.put_state("previous_model", previous, now)
            self.repository.put_state("active_model", {"path": str(path), "model_id": metadata["model_id"], "window_end_exclusive": metadata.get("provenance", {}).get("window_end_exclusive")}, now)
        self.cached, self.signature = None, None
        return metadata["model_id"]
