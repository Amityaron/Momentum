from datetime import date

import pandas as pd

from trading.overlapping_events import merge_saved_event


def test_overlapping_event_keeps_identity_and_uses_first_confirmation_for_quote():
    saved = {
        "security_key": "01081165", "target_date": date(2026, 11, 25),
        "event_id": 1000692, "event_start": pd.Timestamp("2026-11-25 11:31"),
        "event_volume_time": pd.Timestamp("2026-11-25 11:32"),
        "event_confirm_time": pd.Timestamp("2026-11-25 11:32:20"),
        "event_end": pd.Timestamp("2026-11-25 11:32:28.691"),
        "price_min": 1730, "price_max": 1733,
    }
    incoming = dict(saved, event_id=1000691, price_min=1727,
                    event_end=pd.Timestamp("2026-11-25 11:33:03.351"),
                    event_confirm_time=pd.Timestamp("2026-11-25 11:33:03.351"))
    books = pd.DataFrame({
        "book_created_at": pd.to_datetime(["2026-11-25 11:32:20", "2026-11-25 11:32:20", "2026-11-25 11:32:25"]),
        "source_id_key": ["9", "10", "11"], "bid_price_1": [1727, 1728, 1730],
        "ask_price_1": [1728, 1729, 1731],
    })

    class Cursor:
        description = [(name,) for name in saved]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def execute(self, query, parameters):
            assert parameters[:2] == ("01081165", date(2026, 11, 25))
            assert "event_start <= %s AND event_end >= %s" in query

        def fetchall(self):
            return [tuple(saved.values())]

    from types import SimpleNamespace
    repository = SimpleNamespace(connection=SimpleNamespace(cursor=Cursor),
        config=SimpleNamespace(security="01081165", table=lambda name: name))

    merged = merge_saved_event(repository, incoming, books)
    assert merged["event_id"] == 1000692
    assert merged["event_end"] == incoming["event_end"]
    assert merged["event_confirm_time"] == saved["event_confirm_time"]
    assert merged["price_range"] == 6
    assert (merged["bid_price1"], merged["ask_price1"]) == (1728, 1729)

