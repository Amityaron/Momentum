"""Readable progress and outcomes for a closed-day repair followed by SQL RF training."""
from datetime import datetime
import json


def write_report(system,run_id,day,results,audit):
    directory=system.paths["reports"]/run_id
    directory.mkdir(parents=True,exist_ok=True)
    rows={row["security"]:row for row in results}
    lines=["# השלמת Outliers ואימון מודלים", "", f"תאריך השלמה: {day}", "",
           f"עודכן: {datetime.now(system.zone).isoformat()}", "",
           "האימון קורא אירועי Outliers מתוך SQL. יעד האימון ופרטי תיוג נוספים מצורפים ממנגנון המצב הקיים. אין פרסום תחזיות היסטוריות לשרת.", "",
           "| נייר | מצב | אירועים לפני תיקון | אירועים מאושרים | נוספו | עודכנו | הוחרגו | יעדי RF תקינים היום | ימי אימון בפועל | שורות אימון |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for stock in system.enabled():
        row=rows.get(stock.security,{})
        repair,trained=row.get("repair",{}),row.get("training",{})
        values=[stock.security,row.get("status","PENDING"),repair.get("existing_rows"),repair.get("confirmed_events"),repair.get("inserted_events"),repair.get("updated_events"),repair.get("excluded_existing_events"),repair.get("valid_rf_targets"),trained.get("training_dates"),trained.get("training_rows")]
        lines.append("| "+" | ".join("טרם נקבע" if value is None else str(value) for value in values)+" |")
    lines += ["", "## ביקורת תחזיות", "", "```json", json.dumps(audit,indent=2,ensure_ascii=False,default=str), "```", "",
              "## פירוט", ""]
    for row in results:
        lines += [f"### {row['security']}", "", f"מצב: {row['status']}", ""]
        if row.get("repair"):
            repair=row["repair"]
            lines += [f"דוח השלמה וגיבוי הרשומות הקודמות: `{repair['directory']}`", "",
                      "מזהי אירועים קיימים נשמרו. אירועים שלא אושרו בחישוב הסופי נשמרו לתיעוד והוחרגו מאימון, ללא מחיקת שורות.", ""]
        if row.get("training"):
            trained=row["training"]
            lines += [f"מודל: `{trained['model_path']}`", "",
                      f"טווח האימון בפועל: {trained['actual_first_date']} עד {trained['actual_last_date']}.", "",
                      "Confusion Matrix נשמרת בתיקיית reports של המודל. מדדי האימון הם IN_SAMPLE ואינם מדדי בדיקה על מידע נפרד.", ""]
        if row.get("message"): lines += ["שגיאה: "+row["message"], ""]
    path=directory/"DAY_REPAIR_AND_TRAINING_HE.md"
    path.write_text("\n".join(lines),encoding="utf-8")
    (directory/"day_repair_and_training.json").write_text(json.dumps(dict(day=str(day),results=results,prediction_audit=audit),indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    return path
