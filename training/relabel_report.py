"""Progress report for approved labels and SQL-only model retraining."""
import json


def write_report(directory, results, audit):
    directory.mkdir(parents=True, exist_ok=True)
    payload = dict(day="2026-11-10", window_end_inclusive="2026-11-10",
                   results=results, prediction_audit=audit)
    (directory / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    lines = ["# השלמת תיוג ואימון עד 10.11.2026 כולל", "",
             "האימון קורא אירועים מ-SQL בלבד. יעד האימון ופרטי הניהול מצורפים ממנגנון המצב הקיים.", "",
             "הרשומות שהוחרגו הותרו במפורש לאימון לפי בקשת המשתמש. סיבת ההחרגה המקורית נשמרה לתיעוד.", "",
             "| נייר | מצב | רשומות שהושלם להן Y | יעדי RF תקינים מתוכן | שורות אימון | תאריך אימון אחרון בפועל |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in results:
        model = row.get("training", {})
        lines.append("| " + " | ".join(str(value) for value in [
            row["security"], row["status"], row.get("labelled", ""), row.get("valid_targets", ""),
            model.get("training_rows", ""), model.get("actual_last_date", "")]) + " |")
    lines += ["", "## מודלים ופרטי אימות", ""]
    for row in results:
        if row.get("training"):
            model = row["training"]
            lines += [f"- {row['security']}: `{model['model_path']}`", ""]
        if row.get("message"):
            lines += [f"- {row['security']}: {row['message']}", ""]
    lines += ["", "Confusion Matrix נשמרת בתיקיית reports של כל מודל. המדדים הם IN_SAMPLE ולא בדיקה על תקופה נפרדת.",
              "", "נתוני 11.11.2026 אינם נכללים באימון. לא מתפרסמות תחזיות היסטוריות.", "",
              "## ביקורת תחזיות", "", "```json", json.dumps(audit, indent=2, default=str), "```", ""]
    (directory / "RELABEL_AND_TRAINING_HE.md").write_text("\n".join(lines), encoding="utf-8")
