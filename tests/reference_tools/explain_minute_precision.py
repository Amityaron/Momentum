"""Diagnose saved decimal display separately from strict numerical acceptance."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path

import pandas as pd

from production.minute_features import FEATURE_COLUMNS


def displayed_value(actual: str, reference: str) -> Decimal:
    """Reproduce the two observed saved display styles, without a tolerance."""
    value = Decimal(actual)
    if "e" in reference.lower():
        # Saved scientific notation uses three significant digits.
        places = 2 - value.copy_abs().adjusted()
    else:
        # Saved fixed notation allows ten digits including a leading zero.
        places = 9 - max(0, value.copy_abs().adjusted())
    return value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def explain(manifest_path: Path, report_dir: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = pd.read_csv(manifest["output_path"], dtype=str, keep_default_na=False)
    saved = pd.read_csv(manifest["reference_path"], dtype=str, keep_default_na=False)
    actual["created_at"] = pd.to_datetime(actual["created_at"], format="ISO8601")
    saved["created_at"] = pd.to_datetime(saved["time"], format="%d/%m/%Y %H:%M")
    saved["security_key"] = manifest["security"]
    for bound, operation in (("requested_start", "ge"), ("requested_end", "le")):
        if manifest[bound] is not None:
            saved = saved.loc[getattr(saved["created_at"].dt.normalize(), operation)(pd.Timestamp(manifest[bound]))]
    keys = ["security_key", "created_at"]
    if not actual["security_key"].eq(manifest["security"]).all():
        raise ValueError("Unexpected output security")
    joined = actual.merge(saved[keys + FEATURE_COLUMNS], on=keys, how="outer", suffixes=("_actual", "_reference"), validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Precision diagnosis requires identical minute coverage")
    report_dir.mkdir(parents=True, exist_ok=False)
    results, differences = [], []
    for column in FEATURE_COLUMNS:
        exact = reproduced = scientific = 0
        for row in joined[keys + [f"{column}_actual", f"{column}_reference"]].itertuples(index=False, name=None):
            security, timestamp, left, right = row
            same = (left == right == "") or (left != "" and right != "" and Decimal(left) == Decimal(right))
            exact += int(same)
            scientific += int("e" in right.lower())
            match = same or (left != "" and right != "" and displayed_value(left, right) == Decimal(right))
            reproduced += int(match)
            if not match:
                differences.append({"security_key": security, "created_at": timestamp, "column": column, "actual": left, "reference": right, "reason": "not_explained_by_observed_display"})
        results.append({"column": column, "rows": len(joined), "exact_numeric_matches": exact, "observed_display_matches": reproduced, "scientific_reference_values": scientific, "unexplained_values": len(joined) - reproduced})
    pd.DataFrame(results).to_csv(report_dir / "display_diagnosis.csv", index=False, mode="x")
    pd.DataFrame(differences, columns=[*keys, "column", "actual", "reference", "reason"]).to_csv(report_dir / "display_unexplained.csv", index=False, mode="x")
    summary = {
        "run_id": manifest["run_id"], "rows": len(joined), "columns": len(FEATURE_COLUMNS),
        "unexplained_values": len(differences), "observed_format_reproduced": not differences,
        "acceptance_status": "NOT_AN_ACCEPTANCE_TEST", "strict_reference_status": "UNCHANGED",
        "numeric_tolerance_approved": False, "production_values_modified": False,
        "explanation": "Fixed display uses ten digits including the leading zero with decimal half-up rounding. Five small slope values use scientific notation with three significant digits. This is an observed serialization hypothesis, not verified exporter provenance or an approved numerical tolerance.",
    }
    with (report_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    return summary


