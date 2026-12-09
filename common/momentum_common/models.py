"""Model resolution and session pinning without changing immutable bundles."""
from pathlib import Path
import shutil

from production.model_registry import ModelRegistry
from production.model_artifacts import load_model
from production.security_identity import artifact_key
from momentum_common.contracts import assess_calculation_contract


class PinnedModel:
    def __init__(self, bundle):
        self.bundle = bundle

    def active(self):
        return self.bundle


def ready_model(repository, config):
    bundle = ModelRegistry(repository, config).active()
    if bundle is None:
        raise ValueError("No trained model is configured for this security")
    compatibility = verify_calculation_contract(bundle[1], config)
    return bundle[0], {**bundle[1], "runtime_compatibility": compatibility}, bundle[2]


def verify_calculation_contract(metadata, config):
    return assess_calculation_contract(metadata, config)


def import_model(source, model_root, security):
    source = Path(source)
    _, metadata, _ = load_model(source)
    if metadata["security"] != security:
        raise ValueError("Cannot import a different security model")
    target = Path(model_root) / artifact_key(security) / metadata["model_id"]
    if not target.exists():
        shutil.copytree(source.parent, target)
    loaded = load_model(target / source.name)
    if loaded[1]["model_sha256"] != metadata["model_sha256"]:
        raise ValueError("Imported model differs from source")
    return target / source.name
