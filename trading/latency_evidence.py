"""Capture candidate evidence without changing the detection output."""
from time import perf_counter
import hashlib
import pandas as pd
from production.outliers import prepare_event_minutes,add_rolling_thresholds,add_signal_flags
from production.realtime.processor import outlier_settings
from trading.latency import record,CURRENT


def evidence(worker,pair,minutes,candidates,config,now):
    if CURRENT.get() is None:return
    started=perf_counter()
    try:
        settings=outlier_settings(config)
        prepared,coverage=prepare_event_minutes(minutes,settings)
        threshold=add_rolling_thresholds(prepared,settings)
        parts=[add_signal_flags(g,settings) for _,g in threshold.groupby('target_date')]
        flagged=pd.concat(parts) if parts else threshold
        lower=pd.Timestamp(now).floor('min')-pd.Timedelta(minutes=settings.lookback_minutes+settings.lookforward_minutes+2)
        recent=flagged.loc[flagged.time.ge(lower)]
        record('DETECTION_EVIDENCE',asof=now,source_query=worker.cache.last_query,
            coverage=coverage.to_dict('records'),minute_rows=recent.to_dict('records'),
            candidates=[c for c in candidates if pd.Timestamp(c['event_volume_time'])>=lower])
        for kind,frame in pair.items():
            clock=frame.get('source_event_at',frame.get('created_at'))
            record('SOURCE_EVIDENCE',kind=kind,rows=len(frame),
                latest_feature_time=frame['created_at'].max(),latest_exact_time=clock.max(),
                source_hash=hashlib.sha256(pd.util.hash_pandas_object(frame,index=True).values.tobytes()).hexdigest())
        # Preserve changed Deals for replay instead of copying all Books each cycle.
        deals=pair['deals']
        columns=[c for c in ['source_id_key','created_at','source_event_at','price','qty','jumbo'] if c in deals]
        hashes=pd.Series(pd.util.hash_pandas_object(deals[columns],index=False).to_numpy(),index=deals.source_id_key.to_numpy(),dtype='UInt64')
        previous=getattr(worker,'_latency_deal_hashes',None)
        mask=pd.Series(True,index=hashes.index) if previous is None else previous.reindex(hashes.index).ne(hashes).fillna(True)
        removed=[] if previous is None else previous.index.difference(hashes.index).tolist()
        record('DEAL_INPUT_DELTA',baseline=previous is None,changed_rows=deals.loc[mask.to_numpy(),columns].to_dict('records'),removed_ids=removed)
        worker._latency_deal_hashes=hashes
    except Exception as exc:
        record('EVIDENCE_ERROR',error_type=type(exc).__name__,message=str(exc))
    finally:record('EVIDENCE_OVERHEAD',duration_seconds=perf_counter()-started)
