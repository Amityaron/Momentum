"""Refresh the prediction quote export and publish the daily Excel report."""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile

from tools.export_prediction_book_quotes import HORIZONS, OUTPUT, ROOT

REPORT = ROOT / "outputs" / "prediction_analysis" / "momentum_daily_report.xlsx"


def runtime():
    override = os.environ.get("MOMENTUM_REPORT_NODE_ROOT")
    if override:
        candidates = [Path(override)]
    else:
        apps = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "WindowsApps"
        candidates = [path / "dependencies" / "node"
                      for path in sorted(apps.glob("OpenAI.CodexPrimaryRuntime.v*"), reverse=True)]
        candidates.append(Path("C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt/dependencies/node"))
    for root in candidates:
        if (root / "bin" / "node.exe").is_file() and (root / "node_modules" / "@oai" / "artifact-tool").is_dir():
            return root
    raise RuntimeError("Set MOMENTUM_REPORT_NODE_ROOT to the bundled Node runtime directory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-csv", type=Path, help="Build from a saved CSV without accessing SQL")
    parser.add_argument("--security-names", type=Path, help="Optional JSON mapping of security IDs to names")
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--preview-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    node = runtime()
    names = json.loads(args.security_names.read_text(encoding="utf-8-sig")) if args.security_names else {}
    if not isinstance(names, dict) or not all(isinstance(value, str) for value in names.values()):
        parser.error("--security-names requires a JSON object with text values")
    if args.from_csv is None:
        subprocess.run([sys.executable, "-m", "tools.export_prediction_book_quotes", "--market-context"], cwd=ROOT, check=True)
    source = args.from_csv or OUTPUT
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        headers = next(reader)
        rows = list(reader)
    if "prediction_id" not in headers:
        parser.error("CSV lacks prediction_id")
    key = headers.index("prediction_id")
    if any(len(row) != len(headers) for row in rows) or len({row[key] for row in rows}) != len(rows):
        parser.error("CSV has malformed rows or duplicate prediction IDs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="momentum-report-") as scratch:
        payload = Path(scratch) / "report.json"
        payload.write_text(json.dumps(dict(headers=headers, rows=rows, names=names, source=source.name,
                                           horizons=HORIZONS[1:])), encoding="utf-8")
        with NamedTemporaryFile(dir=args.output.parent, suffix=".xlsx", delete=False) as handle:
            draft = Path(handle.name)
        try:
            command = [str(node / "bin" / "node.exe"), str(ROOT / "tools" / "momentum_daily_workbook.mjs"),
                       str(node / "node_modules"), str(payload), str(draft)]
            if args.preview_dir:
                command.append(str(args.preview_dir))
            subprocess.run(command, check=True)
            draft.replace(args.output)
        finally:
            draft.unlink(missing_ok=True)
            draft.with_suffix(".xlsx.inspect.ndjson").unlink(missing_ok=True)
    print(f"{args.output} ({len(rows)} predictions)")


if __name__ == "__main__":
    main()

