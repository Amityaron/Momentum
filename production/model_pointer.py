"""Small atomic model selections, independent of live event workbooks."""
import json
import os
from pathlib import Path
from uuid import uuid4


def read_pointer(config):
    path = Path(config.raw['active_model_file'])
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding='utf-8'))
    if record.get('security') != config.security:
        raise ValueError('Active model pointer belongs to another security')
    return record


def write_pointer(config, record, previous=None):
    path = Path(config.raw['active_model_file'])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    prior = {key:previous[key] for key in ("path","model_id","window_end_exclusive") if key in previous} if previous else None
    value = dict(record, security=config.security, previous=prior)
    try:
        with temporary.open('w', encoding='utf-8') as handle:
            json.dump(value, handle, ensure_ascii=False, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
