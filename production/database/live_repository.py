"""Live SQL event storage with volatile tracking, without Excel access."""
from contextlib import contextmanager
from copy import deepcopy

import pandas as pd

from production.database.repositories import RuntimeRepository


class LiveRepository(RuntimeRepository):
    def __init__(self, connection, config, memory=None):
        self.connection, self.config = connection, config
        self.excel = None
        self.memory = memory if memory is not None else {}

    @contextmanager
    def transaction(self):
        before = deepcopy(self.memory)
        try:
            with super().transaction():
                yield
        except BaseException:
            self.memory.clear()
            self.memory.update(before)
            raise

    def get_state(self, slot):
        return deepcopy(self.memory.get(slot))

    def put_state(self, slot, value, now):
        self.memory[slot] = deepcopy(value)

    def events(self, start, end):
        owner = getattr(self.config, 'event_config', self.config)
        with self.connection.cursor() as cursor:
            cursor.execute(f"SELECT * FROM {self.config.table('outliers')} WHERE security_key=%s AND target_date>=%s AND target_date<%s ORDER BY target_date,event_id",
                           (owner.security, start, end))
            rows = cursor.fetchall()
            columns = [field[0] for field in cursor.description]
        return pd.DataFrame(rows, columns=columns)

    def event(self, day, identity):
        from production.security_identity import source_security
        with self.connection.cursor() as cursor:
            cursor.execute(f"SELECT * FROM {self.config.table('outliers')} WHERE security_key=%s AND target_date=%s AND event_id=%s",
                           (source_security(self.config.security), day, int(identity)))
            rows = cursor.fetchall()
            columns = [field[0] for field in cursor.description]
        if len(rows) != 1:
            raise ValueError('A prediction job requires one canonical Outliers row')
        return dict(zip(columns, rows[0]), event_status="CONFIRMED")
