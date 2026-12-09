"""Worker-local acceleration of the frozen snapshot pipeline, with baseline fallback.

Numerical routines remain in their original modules. No shared mutable cache or
runtime patching is used. The existing processor remains the parity reference.
"""
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context

import pandas as pd

from production.calculation_settings import book_settings
from production.database.repositories import payload_hash
from production.minute_features import calculate_minute_features, filter_trading_hours
from production.realtime import processor
from production.realtime.book_cache import BookFeatureCache
from production.realtime.stage_cache import StageMatchCache
from production.stage_matcher import calculate_stage_features, join_stage_features


class CachedSnapshotProcessor:
    def __init__(self):
        self.books = BookFeatureCache()
        self.matcher = StageMatchCache()
        self.reset()

    def reset(self):
        self.books.reset()
        self.matcher.reset()
        self.context, self.last_asof = None, None
        self.stats = {}

    def measure(self, name, function, *args):
        tick = perf_counter()
        try:
            observer = getattr(self, 'trace_span', lambda *args: nullcontext())
            with observer('COMPUTE_' + name.upper()):
                return function(*args)
        finally:
            self.stats['timings'][name] = perf_counter()-tick

    def snapshot_minutes(self, books, deals, config, asof):
        books = books.loc[books['created_at'].le(asof)].copy()
        deals = deals.loc[deals['created_at'].le(asof)].copy()
        if books.empty or deals.empty:
            raise ValueError('A snapshot needs nonempty available Books and Deals')
        settings = processor.runtime_minute_settings(config)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='book-stage') as executor:
            # Carry the cycle trace into the Stage thread. Both branches use the same cutoff.
            stage_work = executor.submit(copy_context().run, self.snapshot_stage,
                                         books, deals, config, asof, settings)
            minutes = self.measure('minute_features', calculate_minute_features, deals, settings)
            stages, eligible, classified = self.measure('stage_wait', stage_work.result)
        minutes = join_stage_features(minutes, stages)
        current = asof.floor('min')
        if current in minutes.index:
            values = self.measure('partial_stage', processor.partial_stage_durations,
                                  eligible, classified, current, asof)
            for name, value in values.items():
                minutes.loc[current, name] = value
        return minutes

    def classify_books(self, books, config, asof):
        classified = self.measure('book_stage', self.books.calculate, books, book_settings(config.calculations, config.schedule))
        if classified.empty:
            raise ValueError('No eligible Books for this snapshot')
        today = classified.loc[classified['created_at'].dt.normalize().eq(asof.normalize())]
        if today.empty or not today['stage_ready'].all():
            raise ValueError('Insufficient eligible Book history for current-day Stage, unavailable history is not Stage N')
        return classified

    def snapshot_stage(self, books, deals, config, asof, settings):
        classified = self.classify_books(books, config, asof)
        eligible = filter_trading_hours(deals.loc[deals['jumbo'].eq(0)], settings)
        stages, _ = self.measure('stage_matching', self.matcher.calculate, eligible, classified)
        return stages, eligible, classified

    def enrich_selected(self, books, deals, minutes, config, asof, events):
        """Calculate Stage only where a selected event will aggregate its features."""
        asof = pd.Timestamp(asof)
        self.stats = {'timings': {}}
        available_books = books.loc[books['created_at'].le(asof)]
        classified = self.classify_books(available_books, config, asof)
        settings = processor.runtime_minute_settings(config)
        eligible = filter_trading_hours(
            deals.loc[deals['created_at'].le(asof) & deals['jumbo'].eq(0)], settings)
        affected = pd.Series(False, index=minutes.index)
        for event in events:
            volume, confirmation = event['event_volume_time'], event['event_confirm_time']
            affected |= (minutes.index >= min(volume, confirmation)) & (minutes.index <= max(volume, confirmation))
        area = minutes.loc[affected]
        eligible = eligible.loc[eligible['created_at'].dt.floor('min').isin(area.index)]
        # Keep every classified Book on the event date. Turnover matches are date-wide.
        today = classified.loc[classified['created_at'].dt.normalize().eq(asof.normalize())]
        stages, _ = self.measure('stage_matching', calculate_stage_features, eligible, today)
        joined = join_stage_features(area, stages)
        current = asof.floor('min')
        if current in joined.index:
            values = self.measure('partial_stage', processor.partial_stage_durations,
                                  eligible, classified, current, asof)
            for name, value in values.items():
                joined.loc[current, name] = value
        result = minutes.copy()
        for name in joined.columns.difference(minutes.columns):
            default = '' if name == 'stage' else 0
            result[name] = joined[name].reindex(result.index, fill_value=default)
        return result

    def calculate(self, books, deals, config, asof):
        asof = pd.Timestamp(asof)
        if asof.tzinfo is not None:
            raise ValueError('Runtime snapshots use naive local market timestamps')
        context = payload_hash(dict(security=config.security, calculations=config.calculations,
                                    schedule=config.schedule, features=config.rf.features))
        reset = self.context != context or (self.last_asof is not None and (
            asof < self.last_asof or asof.date() != self.last_asof.date()))
        if reset:
            self.reset()
        self.stats = dict(enabled=True, reset=reset, fallback=False, timings={})
        tick = perf_counter()
        try:
            minutes = self.snapshot_minutes(books, deals, config, asof)
            events = self.measure('event_detection', processor.provisional_events, minutes, config, asof)
            events = self.measure('price_features', processor.add_price_features, events, minutes, config, asof)
            for event in events:
                missing = set(config.rf.features)-set(event)
                if missing:
                    raise ValueError(f'Configured live features are not calculated: {sorted(missing)}')
            self.stats.update(book_features=dict(self.books.stats), stage_matching=dict(self.matcher.stats))
            self.context, self.last_asof = context, asof
        except Exception as error:
            self.reset()
            # The frozen path is authoritative when acceleration fails.
            minutes, events = processor.process_snapshot(books, deals, config, asof)
            self.stats = dict(enabled=True, reset=True, fallback=True,
                              fallback_reason=type(error).__name__, timings={})
        self.stats['timings']['total_seconds'] = perf_counter()-tick
        return minutes, events
