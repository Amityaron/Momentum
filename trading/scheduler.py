"""Bounded scheduling without overlapping stock cycles or an accumulating backlog."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep
from trading.latency import scheduled_call


class Scheduler:
    def __init__(self, securities, workers, clock=monotonic):
        self.stocks = securities
        self.clock = clock
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="momentum-trading")
        self.workers = workers
        self.pending = {}
        self.due = {stock.security: 0.0 for stock in securities}

    def tick(self, submit, completed):
        tick = self.clock()
        for security, (future, started, interval) in list(self.pending.items()):
            if future.done():
                del self.pending[security]
                # Start-to-start cadence. Slow cycles never create catch-up jobs.
                self.due[security] = max(started + interval, tick)
                completed(security, future, tick - started, interval)
        available = self.workers - len(self.pending)
        candidates = sorted((stock for stock in self.stocks if stock.security not in self.pending and self.due[stock.security] <= tick), key=lambda stock: self.due[stock.security])
        for stock in candidates[:available]:
            self.pending[stock.security] = (self.executor.submit(scheduled_call, submit, stock, tick, self.due[stock.security]), tick, stock.raw["poll_seconds"])

    def close(self, completed=None):
        self.executor.shutdown(wait=True, cancel_futures=True)
        if completed:
            for security,(future,started,interval) in list(self.pending.items()):
                if not future.cancelled():
                    completed(security,future,self.clock()-started,interval)
        self.pending.clear()
