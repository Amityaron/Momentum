"""One-time verified model selection migration. Never reads market sources."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'common'))

from momentum_common.config import SystemConfig
from momentum_common.models import verify_calculation_contract
from production.excel_state import ExcelState
from production.model_artifacts import load_model
from production.model_pointer import read_pointer, write_pointer


def migrate(system, apply=False):
    rows = []
    for stock in system.enabled():
        try:
            pointer = read_pointer(stock)
            existing = pointer is not None
            if pointer is None:
                legacy = ExcelState(stock.raw['state_file'],stock.security,None)
                if legacy.journal.exists():
                    raise ValueError('Pending Excel handoff needs recovery before model pointer migration')
                pointer = legacy.get('active_model')
            if pointer is None:
                rows.append(dict(security=stock.security,status='NO_MODEL'))
                continue
            _,metadata,settings = load_model(Path(pointer['path']))
            if metadata['security']!=stock.security or settings.features!=stock.rf.features or settings.target!=stock.rf.target:
                raise ValueError('Selected model identity, target or features do not match the profile')
            verify_calculation_contract(metadata,stock)
            if apply and not existing:
                write_pointer(stock,pointer)
            rows.append(dict(security=stock.security,status='READY' if existing or apply else 'MIGRATION_REQUIRED',
                             model_id=metadata['model_id'],path=str(stock.raw['active_model_file'])))
        except Exception as exc:
            rows.append(dict(security=stock.security,status='FAILED',message=str(exc)))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='config/system.yaml')
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    rows=migrate(SystemConfig(args.config),apply=args.apply)
    folder=ROOT/'reports/two_projects/sql_jobs_20261116'
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'model_migration.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(rows,ensure_ascii=False),flush=True)
    return int(any(row['status']=='FAILED' for row in rows))


if __name__=='__main__':
    raise SystemExit(main())
