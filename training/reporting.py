"""Persist a readable per-security training outcome and source-day audit."""
from datetime import datetime
import json
from pathlib import Path
from production.security_identity import artifact_key


def write_training_report(system, run_id, results):
    if all(stock.training["mode"] == "sql" for stock in system.enabled()):
        return write_sql_training_report(system, run_id, results)
    directory = system.paths["reports"] / run_id
    directory.mkdir(parents=True, exist_ok=True)
    by_security = {row["security"]:row for row in results}
    lines = ["# דוח אימון על הימים הזמינים", "", f"מזהה ריצה: `{run_id}`", "",
             f"עודכן: {datetime.now(system.zone).isoformat()}", "",
             "נוכחות נתונים ביום אינה מוכיחה שכל הרשומות באותו יום שלמות. מספר ימי RF מתייחס לימים עם אירועים מתויגים שנכנסו למודל.", "",
             "| נייר | ימים צפויים | Books | Deals | שני המקורות | ימים כשירים לחישוב | ימי RF בפועל | שורות RF | מצב |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    audits = []
    for stock in system.enabled():
        result = by_security.get(stock.security, {})
        preparation = result.get("preparation", result.get("bootstrap", {}))
        coverage_path = Path(preparation.get("directory", directory/artifact_key(stock.security)/"bootstrap"))/"coverage_summary.json"
        coverage = json.loads(coverage_path.read_text(encoding="utf-8")) if coverage_path.exists() else {}
        trained = result.get("training", {})
        audit = dict(security=stock.security, status=result.get("status", "PENDING"),
                     coverage=coverage, training=trained, error=result.get("message"), coverage_report=str(coverage_path))
        audits.append(audit)
        fields = [stock.security, coverage.get("expected_days"), coverage.get("books_days"), coverage.get("deals_days"),
                  coverage.get("both_sources_days"), coverage.get("eligible_minute_days"), trained.get("training_dates"),
                  trained.get("training_rows"), audit["status"]]
        lines.append("| " + " | ".join("טרם נקבע" if value is None else str(value) for value in fields) + " |")
    lines += ["", "## פירוט לכל נייר", ""]
    for audit in audits:
        lines += [f"### {audit['security']}", "", f"מצב: {audit['status']}", ""]
        coverage, trained = audit["coverage"], audit["training"]
        if coverage:
            lines += [f"טווח מבוקש: {coverage['window_start']} עד {coverage['window_end_inclusive']}, כולל יום הסיום.", "",
                      f"ימים שחסר בהם לפחות מקור אחד: {coverage['missing_source_days']}.", "",
                      f"דוח מפורט ורשימת תאריכים: `{audit['coverage_report']}`", ""]
            excluded = coverage.get("source_ready_but_excluded_dates")
            if excluded:
                lines += ["ימים עם שני המקורות שלא נכללו בחישוב הדקות בגלל זמינות Stage או סינון הדקות: " + ", ".join(excluded), ""]
        if trained:
            lines += [f"מודל: `{trained.get('model_path')}`", "",
                      f"טווח האירועים שנכנסו בפועל: {trained.get('actual_first_date')} עד {trained.get('actual_last_date')}.", "",
                      f"אירועים שנדחו בגלל יעד לא תקין או חסר: {trained.get('rejected_rows')}.", "",
                      "מדדי המודל ו־Confusion Matrix נשמרים בתיקיית reports לצד המודל. המדדים מחושבים על נתוני האימון ומסומנים IN_SAMPLE.", ""]
        if audit["error"]:
            lines += ["סיבת הכישלון: " + audit["error"], ""]
    (directory/"training_report_HE.md").write_text("\n".join(lines), encoding="utf-8")
    (directory/"training_report.json").write_text(json.dumps(audits, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return directory/"training_report_HE.md"


def write_sql_training_report(system, run_id, results):
    directory = system.paths["reports"] / run_id
    directory.mkdir(parents=True, exist_ok=True)
    by_security = {row["security"]:row for row in results}
    lines = ["# דוח תיוג יומי ואימון מתוך SQL", "", f"מזהה ריצה: `{run_id}`", "",
             "האירועים נקראים מטבלת Outliers ב-SQL. Deals של יום התיוג משמשים לחישוב Y בלבד. אין בנייה שנתית מחדש, אין קריאת Books ואין יצירת תחזיות היסטוריות.", "",
             "| נייר | יום תיוג | אירועים ביום | יעדי RF חסרים ביום | ימי RF באימון | שורות RF | מצב |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    audits = []
    for stock in system.enabled():
        row = by_security.get(stock.security,{})
        labels = row.get("labels",[])
        trained = row.get("training",{})
        audits.append(dict(row, security=stock.security, status=row.get("status","PENDING"), training=trained, labels=labels))
        values = [stock.security, ",".join(item["date"] for item in labels),
                  sum(item["events"] for item in labels) if labels else "",
                  sum(item["missing_targets"] for item in labels) if labels else "",
                  trained.get("training_dates",""), trained.get("training_rows",""),
                  row.get("status","PENDING")]
        lines.append("| "+" | ".join(map(str,values))+" |")
    for row in results:
        lines += ["", f"## {row['security']}", ""]
        if row.get("training"):
            model = row["training"]
            lines += [f"מודל: `{model['model_path']}`", "",
                      f"טווח שנכנס בפועל: {model['actual_first_date']} עד {model['actual_last_date']}.", "",
                      "מודל RF אומן רק על אירועי SQL עם יעד תקין. יעד שתי הדקות ופרטי הניהול מצורפים ממנגנון המצב הקיים. פיצרים חסרים מטופלים על ידי מנגנון ההשלמה של המודל.", "",
                      "דוחות Confusion Matrix נשמרו לצד המודל. המדדים הם IN_SAMPLE. אימות מלא של התאמה לחישוב חי טרם הושלם.", ""]
        if row.get("message"):
            lines += ["שגיאה: "+row["message"], ""]
    (directory/"training_report_HE.md").write_text("\n".join(lines),encoding="utf-8")
    (directory/"training_report.json").write_text(json.dumps(audits,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    return directory/"training_report_HE.md"
