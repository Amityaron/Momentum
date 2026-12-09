"""Buffered per-cycle latency records with thread-local correlation and rotation."""
from contextvars import ContextVar
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
from logging.handlers import RotatingFileHandler
from threading import Lock
from time import perf_counter
from uuid import uuid4
import json
import logging
import os

CURRENT=ContextVar('latency_cycle',default=None)
SCHEDULE=ContextVar('latency_schedule',default=None)
WRITER_LOCK=Lock()
CAPTURE_SECONDS=15*60


def record(action, **values):
    trace=CURRENT.get()
    if trace is not None:
        trace['records'].append(dict(time=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=perf_counter()-trace['started'],action=action,**values))


@contextmanager
def span(action, **values):
    start=perf_counter()
    record(action+'_START',**values)
    try:
        yield
    except BaseException as exc:
        record(action+'_END',duration_seconds=perf_counter()-start,outcome='ERROR',error_type=type(exc).__name__,**values)
        raise
    else:
        record(action+'_END',duration_seconds=perf_counter()-start,outcome='OK',**values)


def writer_for(log):
    if not hasattr(log,'directory') or not hasattr(log,'run_id'):
        return None
    with WRITER_LOCK:
        if hasattr(log, '_latency_deadline') and perf_counter() >= log._latency_deadline:
            if not getattr(log, '_latency_finished', False):
                log._latency_finished = True
                log.emit('LATENCY_CAPTURE_FINISHED','Detailed capture window ended. Trading continues normally',
                    latency_path=str(log.directory/f'latency_{log.run_id}.jsonl'),capture_seconds=CAPTURE_SECONDS)
            return None
        if not hasattr(log,'_latency_handler'):
            handler=RotatingFileHandler(log.directory/f'latency_{log.run_id}.jsonl',maxBytes=20_000_000,backupCount=15,encoding='utf-8')
            handler.setFormatter(logging.Formatter('%(message)s'))
            log._latency_handler=handler
            log._latency_deadline=perf_counter()+CAPTURE_SECONDS
            log.emit('LATENCY_LOG_ENABLED','Detailed timing evidence enabled',latency_path=str(log.directory/f'latency_{log.run_id}.jsonl'))
        return log._latency_handler


def traced_cycle(function):
    @wraps(function)
    def wrapped(self,*args,**kwargs):
        try:handler=writer_for(self.log)
        except Exception:handler=None
        if handler is None:return function(self,*args,**kwargs)
        trace=dict(cycle_id=uuid4().hex,security=self.owner.security,run_id=self.log.run_id,
                   started=perf_counter(),records=[])
        token=CURRENT.set(trace)
        record('CYCLE_START',schedule=SCHEDULE.get())
        try:
            result=function(self,*args,**kwargs)
            record('CYCLE_RESULT',result=result)
            return result
        except BaseException as exc:
            record('CYCLE_ERROR',error_type=type(exc).__name__,message=str(exc))
            raise
        finally:
            record('CYCLE_END',duration_seconds=perf_counter()-trace['started'])
            CURRENT.reset(token)
            payload={key:value for key,value in trace.items() if key!='started'}
            text=json.dumps(payload,ensure_ascii=False,default=str)
            for key,value in os.environ.items():
                if 'PASSWORD' in key.upper() and value:text=text.replace(value,'[REDACTED]')
            start=perf_counter()
            try:
                handler.handle(logging.LogRecord('latency',logging.INFO,'',0,text,(),None))
                self.log.emit('LATENCY_CYCLE_SAVED','Detailed cycle evidence saved',security=self.owner.security,
                    cycle_id=trace['cycle_id'],latency_write_seconds=perf_counter()-start,latency_bytes=len(text.encode('utf-8')))
            except Exception:
                # Diagnostics must never roll back or repeat a published event.
                self.log.emit('LATENCY_WRITE_FAILED','Detailed cycle evidence could not be written',security=self.owner.security,level='WARNING')
    return wrapped


def scheduled_call(function,stock,submitted,due):
    token=SCHEDULE.set(dict(submitted_monotonic=submitted,due_monotonic=due,
        overdue_before_submission_seconds=max(0,submitted-due) if due else None,
        executor_wait_seconds=max(0,perf_counter()-submitted)))
    try:return function(stock)
    finally:SCHEDULE.reset(token)


class CursorProxy:
    def __init__(self,cursor):self.inner=cursor
    def __getattr__(self,name):return getattr(self.inner,name)
    def __enter__(self):self.inner.__enter__();return self
    def __exit__(self,*args):return self.inner.__exit__(*args)
    def execute(self,query,params=None):
        # Query templates contain placeholders. Parameter values are excluded.
        with span('SQL_EXECUTE',query_template=str(query)[:2000]):
            return self.inner.execute(query,params) if params is not None else self.inner.execute(query)
    def fetchall(self):
        with span('SQL_FETCH_ALL'):
            result=self.inner.fetchall()
            record('SQL_FETCH_ROWS',rows=len(result))
            return result
    def fetchmany(self,*args):
        with span('SQL_FETCH_MANY'):
            result=self.inner.fetchmany(*args)
            record('SQL_FETCH_ROWS',rows=len(result))
            return result
    def fetchone(self):
        with span('SQL_FETCH_ONE'):return self.inner.fetchone()


class ConnectionProxy:
    def __init__(self,connection):self.inner=connection
    def __getattr__(self,name):return getattr(self.inner,name)
    def cursor(self,*args,**kwargs):return CursorProxy(self.inner.cursor(*args,**kwargs))
    def commit(self):
        with span('SQL_COMMIT'):return self.inner.commit()
    def rollback(self):
        with span('SQL_ROLLBACK'):return self.inner.rollback()


@contextmanager
def traced_connection(factory):
    with span('SQL_CONNECT'):connection=factory()
    try:
        with connection as opened:
            yield ConnectionProxy(opened) if CURRENT.get() is not None else opened
    finally:record('SQL_CONNECTION_CLOSED')


@contextmanager
def traced_lock(lock):
    with span('SOURCE_LOCK_WAIT'):lock.__enter__()
    try:yield
    except BaseException as exc:
        if not lock.__exit__(type(exc),exc,exc.__traceback__):raise
    else:lock.__exit__(None,None,None)
