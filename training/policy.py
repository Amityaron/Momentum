"""Explicit session permission and per-security coordination for training."""
from contextlib import contextmanager, ExitStack
from datetime import timedelta


def check_training_window(stock, now):
    """Allow today's history only after the configured session close delay."""
    _, end = stock.training_window()
    last = end - timedelta(days=1)
    if last > now.date():
        raise ValueError("The configured training range ends in the future")
    if last == now.date() and stock.trading_date(last) and not stock.can_close(last, now):
        ready = stock.close_time(last) + timedelta(minutes=stock.schedule["close_delay_minutes"])
        raise ValueError(f"The configured training end date has not closed. Available after {ready.isoformat()}")


def check_training_session(stock, now):
    during_market = stock.during_market(now)
    if during_market and not stock.training.get("allow_during_market", False):
        raise ValueError("Training during market hours is disabled. Set training.allow_during_market: true for this security to allow it")
    return during_market


@contextmanager
def training_locks(repository, stock):
    """Serialize trainers, and allow live cycles only when explicitly configured."""
    with ExitStack() as stack:
        stack.enter_context(repository.lock("training_run"))
        if not stock.training.get("allow_during_market", False):
            stack.enter_context(repository.lock("live"))
        yield
