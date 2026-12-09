"""Reuse validated row-local Book calculations without freezing Stage thresholds."""
from dataclasses import astuple

import pandas as pd

from production.book_stage import (
    _validate_identity, calculate_book_features, classify_book_features,
)


class BookFeatureCache:
    def __init__(self):
        self.reset()

    def reset(self):
        self.signature = None
        self.fingerprints = None
        self.features = None
        self.stats = {}

    def calculate(self, books, settings):
        _validate_identity(books)
        signature = (astuple(settings), tuple(books.columns), tuple(map(str, books.dtypes)))
        if self.signature != signature:
            self.reset()
        hashes = pd.util.hash_pandas_object(books, index=False).to_numpy()
        current = pd.Series(hashes, index=books['source_id_key'].to_numpy(), dtype='UInt64')
        changed = current.index if self.fingerprints is None else current.index[
            self.fingerprints.reindex(current.index).ne(current).fillna(True).to_numpy(dtype=bool)]
        fresh = calculate_book_features(books.loc[books['source_id_key'].isin(changed)], settings)
        retained = fresh.iloc[:0] if self.features is None else self.features.loc[
            self.features['source_id_key'].isin(current.index)
            & ~self.features['source_id_key'].isin(changed)]
        features = pd.concat([retained, fresh], ignore_index=True)
        order = pd.Series(range(len(books)), index=books['source_id_key'])
        features['_raw_order'] = features['source_id_key'].map(order)
        features = features.sort_values(['created_at', '_raw_order']).drop(
            columns='_raw_order').reset_index(drop=True)
        # The next eligible row can change when a late row is added or removed.
        following = features.groupby('day')['created_at'].shift(-1)
        features['delta_ms_day'] = (following-features['created_at']).dt.total_seconds()*1000
        result = classify_book_features(features, settings)
        result.attrs['book_stage'].update(input_rows=len(books), output_rows=len(result),
                                         filtered_rows=len(books)-len(result))
        self.signature, self.fingerprints, self.features = signature, current, features
        self.stats = dict(input_rows=len(books), recomputed_rows=len(changed),
                          reused_rows=len(books)-len(changed))
        return result
