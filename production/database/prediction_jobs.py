"""Durable deferred forecasts, separate from immediate starred publication."""
import pandas as pd

from production.mysql_connection import quote_identifier
from production.database.prediction_identity import prediction_scope

REQUIRED = {'security_key','source_security_key','target_date','event_id','model_id',
            'predict_after','status','attempts','last_error','created_at','updated_at'}
IDENTITY = ('security_key','target_date','event_id')


class PredictionJobs:
    def __init__(self, connection, config):
        self.connection, self.config = connection, config
        self.name = config.raw.get('prediction_jobs_table', 'momentum_prediction_jobs')
        self.table = f'{quote_identifier(config.db.database)}.{quote_identifier(self.name)}'

    def validate(self):
        with self.connection.cursor() as cursor:
            cursor.execute('SELECT COLUMN_NAME FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=%s AND TABLE_NAME=%s',
                           (self.config.db.database, self.name))
            columns = {row[0] for row in cursor.fetchall()}
            if REQUIRED - columns:
                raise ValueError(f'Prediction jobs lacks columns: {sorted(REQUIRED-columns)}')
            cursor.execute('SELECT INDEX_NAME,COLUMN_NAME,SEQ_IN_INDEX FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=%s AND TABLE_NAME=%s AND NON_UNIQUE=0 AND SUB_PART IS NULL ORDER BY INDEX_NAME,SEQ_IN_INDEX',
                           (self.config.db.database, self.name))
            indexes = {}
            for name, column, position in cursor.fetchall():
                indexes.setdefault(name, []).append((position, column))
            if not any(tuple(column for _,column in sorted(parts)) == IDENTITY for parts in indexes.values()):
                raise ValueError('Prediction jobs requires UNIQUE(security_key,target_date,event_id). Run prepare_prediction_jobs.sql with an authorized SQL user')
        self.connection.rollback()

    def enqueue(self, descriptor, event, now, status='PENDING', error=None):
        recorded_at = max(now, self.config.now())
        with self.connection.cursor() as cursor:
            cursor.execute(f"INSERT INTO {self.table} (security_key,source_security_key,target_date,event_id,model_id,predict_after,status,attempts,last_error,created_at,updated_at) VALUES ({','.join(['%s']*11)}) ON DUPLICATE KEY UPDATE security_key=security_key",
                (descriptor['security_key'], self.config.source_security, pd.Timestamp(event['target_date']).date(), int(event['event_id']),
                 descriptor['model_id'], descriptor['predict_after'], status, int(status=='FAILED'), error, recorded_at, recorded_at))

    def pending(self, day):
        with self.connection.cursor() as cursor:
            cursor.execute(f"SELECT security_key,source_security_key,target_date,event_id,model_id,predict_after,status,attempts FROM {self.table} WHERE source_security_key=%s AND status='PENDING' AND target_date<=%s ORDER BY predict_after,event_id",
                           (self.config.source_security, day))
            columns = [field[0] for field in cursor.description]
            return [dict(zip(columns,row)) for row in cursor.fetchall()]

    def finish(self, job, now, error=None):
        recorded_at = max(now, self.config.now())
        with self.connection.cursor() as cursor:
            cursor.execute(f"UPDATE {self.table} SET status=%s,attempts=attempts+1,last_error=%s,updated_at=%s WHERE security_key=%s AND target_date=%s AND event_id=%s AND status='PENDING'",
                           ('FAILED' if error else 'DONE',error,recorded_at,job['security_key'],job['target_date'],int(job['event_id'])))

    def snapshots(self, profile, day, after_id=0):
        scope, parameters = prediction_scope(profile)
        with self.connection.cursor() as cursor:
            cursor.execute(f"SELECT prediction_id,event_snapshot_json FROM {self.config.table('predictions')} WHERE {scope} AND target_date=%s AND prediction_id>%s AND event_snapshot_json IS NOT NULL ORDER BY prediction_id",
                           (*parameters, day, after_id))
            return list(cursor.fetchall())
