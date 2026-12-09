"""Small command line interface shared by two independently installed apps."""
import argparse
from datetime import datetime, timedelta
import getpass
import json
import os
from pathlib import Path
import sys

from momentum_common.config import SystemConfig
from momentum_common.logging import RunLog, configuration_failure


def main(project, argv=None):
    parser = argparse.ArgumentParser(description=f"Momentum {project}")
    parser.add_argument("--config", type=Path, default=Path("config/system.yaml"))
    parser.add_argument("--check", action="store_true", help="Read-only SQL and readiness checks")
    parser.add_argument("--validate-config", action="store_true", help="Validate local configuration without SQL")
    if project == "trading":
        parser.add_argument("--once", action="store_true", help="Run one cycle for every enabled security")
        parser.add_argument("--preview", action="store_true", help="Compute predictions without SQL writes, requires --once")
        parser.add_argument("--asof", help="Read-only replay clock, requires --preview --once")
    if project == "training":
        parser.add_argument("--activate-model", type=Path, help="Select an existing verified model for the next trading session")
        parser.add_argument("--security", help="Security for explicit model selection")
    args = parser.parse_args(argv)
    log = None
    try:
        system = SystemConfig(args.config)
        log = RunLog(system, project)
        log.emit("CONFIG_VALID", "Unified configuration loaded", securities=[stock.security for stock in system.enabled()])
        if not system.enabled() and not getattr(args,"activate_model",None):
            log.emit("NO_ENABLED_SECURITIES", "No stocks are enabled", level="WARNING")
            return 0
        if args.validate_config:
            log.summary([dict(security=stock.security, status="CONFIG_VALID", features=list(stock.rf.features), window_start=str(stock.training_window()[0]), window_end_inclusive=str(stock.training_window()[1] - timedelta(days=1)), window_end_exclusive=str(stock.training_window()[1])) for stock in system.enabled()])
            return 0
        if project == "trading" and (args.preview and not args.once or args.asof and not (args.once and args.preview)):
            raise ValueError("Replay requires --preview --once, preview requires --once")
        # Prompt once on the controlling thread, never in background workers.
        for stock in system.enabled():
            name = stock.db.password_env
            if not os.environ.get(name):
                if not sys.stdin.isatty():
                    raise ValueError(f"Set {name} before a noninteractive run")
                os.environ[name] = getpass.getpass("MySQL password: ")
        if project == "trading":
            from trading.service import run_trading
            asof = datetime.fromisoformat(args.asof) if args.asof else None
            if asof is not None and asof.tzinfo is not None:
                raise ValueError("--asof must use naive local market time")
            return run_trading(system, log, check=args.check, once=args.once, preview=args.preview, asof=asof)
        if args.activate_model:
            if not args.security or args.check:
                raise ValueError("--activate-model requires --security and cannot be combined with --check")
            from production.security_identity import normalize_identity
            from production.mysql_connection import connect_mysql
            from production.database.repositories import RuntimeRepository
            from production.model_registry import ModelRegistry
            from momentum_common.models import import_model, verify_calculation_contract
            from production.model_artifacts import load_model
            selected = [stock for stock in system.stocks if stock.security == normalize_identity(args.security)]
            if not selected:
                raise ValueError("Security is not present in system.yaml")
            stock = selected[0]
            path = import_model(args.activate_model.resolve(),system.paths["models"],stock.security)
            verify_calculation_contract(load_model(path)[1],stock)
            with connect_mysql(stock.db) as connection:
                identity = ModelRegistry(RuntimeRepository(connection,stock),stock).activate(path,stock.now(),allow_older=True)
            log.emit("MODEL_PUBLISHED","Verified model selected for the next trading session",security=stock.security,model_id=identity,model_path=str(path))
            return 0
        if args.security:
            raise ValueError("Use the stock list in system.yaml for a normal training run")
        from training.runner import run_training
        return run_training(system, log, check=args.check)
    except KeyboardInterrupt:
        if log:
            log.emit("STOPPED", "Operation interrupted, incomplete models are not published", level="WARNING")
        return 130
    except Exception as exc:
        if log:
            log.failure("RUN_FAILED", exc)
        else:
            print(configuration_failure(project,exc),file=sys.stderr)
        return 1
    finally:
        if log:
            log.close()
