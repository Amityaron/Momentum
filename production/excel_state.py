"""Per-security Excel runtime state with locking and recoverable SQL commit handoff."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, date
import json
import os
from pathlib import Path
import time

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill


@contextmanager
def file_lock(path, timeout=15):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        started = time.monotonic()
        while True:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() - started > timeout:
                    raise RuntimeError("Another process is updating the Excel runtime file") from None
                time.sleep(.1)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class ExcelState:
    def __init__(self, path, security, connection):
        self.path, self.security, self.connection = Path(path), security, connection
        self.pending = self.path.with_suffix(".pending.xlsx")
        self.journal = self.path.with_suffix(".pending.json")
        self.guard = self.path.with_suffix(".lock")
        self.data = None
        self.watches = {}

    def _promote(self):
        try:
            os.replace(self.pending, self.path)
        except PermissionError:
            raise RuntimeError(f"Close the Excel runtime workbook before continuing: {self.path}") from None

    def _recover(self):
        if not self.journal.exists():
            return
        from production.database.repositories import clean
        record = json.loads(self.journal.read_text(encoding="utf-8"))
        if record["security"] != self.security:
            raise ValueError("Pending Excel state belongs to a different security")
        matched = True
        with self.connection.cursor() as cursor:
            for witness in record["witnesses"]:
                cursor.execute(witness["sql"], tuple(witness["parameters"]))
                if clean(cursor.fetchall()) != witness["rows"]:
                    matched = False
        if matched and self.pending.exists():
            self._promote()
        elif self.pending.exists():
            self.pending.unlink()
        self.journal.unlink()

    def _read(self):
        if not self.path.exists():
            return {}
        workbook = load_workbook(self.path, read_only=True, data_only=False)
        try:
            if str(workbook["Overview"]["B3"].value) != self.security:
                raise ValueError("Excel runtime file belongs to a different security")
            sheet = workbook["State"]
            if [cell.value for cell in sheet[1]] != ["slot", "part", "value_json", "updated_at"]:
                raise ValueError("Excel runtime State columns were changed")
            grouped = {}
            for slot, part, value, updated in sheet.iter_rows(min_row=2, values_only=True):
                if slot is not None:
                    grouped.setdefault(slot, []).append((int(part), value, updated))
            result = {}
            for slot, parts in grouped.items():
                parts.sort()
                if [part[0] for part in parts] != list(range(1, len(parts) + 1)):
                    raise ValueError("Excel state contains missing or duplicate JSON parts")
                result[slot] = {"value": json.loads("".join(part[1] for part in parts)), "updated_at": parts[0][2]}
            return result
        finally:
            workbook.close()

    def get(self, slot):
        if self.data is not None:
            return deepcopy(self.data.get(slot, {}).get("value"))
        with file_lock(self.guard):
            self._recover()
            return deepcopy(self._read().get(slot, {}).get("value"))

    def scan(self, start, end):
        if self.data is not None:
            return {key: deepcopy(row["value"]) for key, row in self.data.items() if start <= key < end}
        with file_lock(self.guard):
            self._recover()
            return {key: row["value"] for key, row in self._read().items() if start <= key < end}

    def put(self, slot, value, now):
        if self.data is None:
            raise RuntimeError("Excel state writes require a repository transaction")
        from production.database.repositories import clean
        self.data[slot] = {"value": clean(value), "updated_at": now}

    def begin(self):
        self._guard = file_lock(self.guard)
        self._guard.__enter__()
        try:
            self._recover()
            self.data = self._read()
            self.watches = {}
        except BaseException:
            self.release()
            raise

    def watch(self, sql, parameters):
        from production.database.repositories import encode
        self.watches[encode([sql, parameters])] = (sql, parameters)

    def _write(self):
        from production.database.repositories import encode
        workbook = Workbook()
        overview = workbook.active
        overview.title = "Overview"
        active = self.data.get("active_model", {}).get("value", {})
        last_cycle = self.data.get("last_live_cycle", {}).get("value", {})
        last_training = self.data.get("last_training", {}).get("value", {})
        for row in [["Momentum runtime state"], [], ["Security", self.security], ["Active model", active.get("model_id")], ["Model path", active.get("path")], ["Last live snapshot", last_cycle.get("asof")], ["Last training", last_training.get("recorded_at")], [], ["Keep this workbook closed while the service is writing."]]:
            overview.append(row)
        overview["B3"].number_format = "@"
        state = workbook.create_sheet("State")
        state.append(["slot", "part", "value_json", "updated_at"])
        events = workbook.create_sheet("Events")
        events.append(["Date", "Event ID", "Status", "Revision", "Y", "Target +2", "Labels", "Observed at"])
        for slot, record in sorted(self.data.items()):
            serialized = encode(record["value"])
            for index in range(0, len(serialized), 30000):
                state.append([slot, index // 30000 + 1, serialized[index:index + 30000], record["updated_at"]])
            if slot.startswith("event:"):
                _, day, identity = slot.split(":")
                value = record["value"]
                events.append([date.fromisoformat(day), int(identity), value.get("event_status"), value.get("event_revision"), value.get("Y"), value.get("Y_hat_at_p_t_plus_2"), value.get("labels_status"), value.get("features_observed_at")])
                events.cell(events.max_row, 1).number_format = "yyyy-mm-dd"
        for sheet in workbook:
            sheet.sheet_view.showGridLines = False
            for cell in sheet[1]:
                cell.font = Font(name="Arial", bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="243746")
            sheet.column_dimensions["A"].width = 36
            sheet.column_dimensions["B"].width = 42
        overview["A1"].font = Font(name="Arial", size=14, bold=True)
        overview["A1"].fill = PatternFill(fill_type=None)
        state.column_dimensions["B"].width = 8
        state.column_dimensions["C"].width = 90
        state.column_dimensions["D"].width = 24
        for sheet in (state, events):
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(vertical="center")
            for column in range(3, 9):
                if sheet is events:
                    sheet.column_dimensions[chr(64 + column)].width = 22
        for row in state.iter_rows(min_row=2):
            row[3].number_format = "yyyy-mm-dd hh:mm:ss"
        workbook.save(self.pending)
        workbook.close()
        with self.pending.open("r+b") as handle:
            os.fsync(handle.fileno())

    def prepare(self):
        from production.database.repositories import clean
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write()
        witnesses = []
        with self.connection.cursor() as cursor:
            for sql, parameters in self.watches.values():
                cursor.execute(sql, parameters)
                witnesses.append({"sql": sql, "parameters": clean(parameters), "rows": clean(cursor.fetchall())})
        atomic_json(self.journal, {"security": self.security, "witnesses": witnesses})

    def commit(self):
        self._promote()
        self.journal.unlink()

    def abort(self):
        for path in (self.pending, self.journal):
            if path.exists():
                path.unlink()

    def release(self):
        self.data = None
        self.watches = {}
        if hasattr(self, "_guard"):
            self._guard.__exit__(None, None, None)
            del self._guard
