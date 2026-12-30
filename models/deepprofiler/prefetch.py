"""Bounded, ordered site loading for DeepProfiler clients."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager


@contextmanager
def prefetch_sites(rows, read, *, depth=8, can_prefetch=None):
    """Yield a reader for the same row objects, consumed once in input order.

    Only submit thread-safe, read-only work. Rows rejected by can_prefetch
    run on the calling thread when requested. Exit drains running reads.
    """
    if not isinstance(depth, int) or depth < 1:
        raise ValueError("depth must be a positive integer")
    remaining = iter(rows)
    pending = deque()
    pool = ThreadPoolExecutor(max_workers=depth)

    def submit():
        try:
            row = next(remaining)
        except StopIteration:
            return
        allowed = can_prefetch is None or can_prefetch(row)
        pending.append((row, pool.submit(read, row) if allowed else None))

    def take(row):
        if not pending or pending[0][0] is not row:
            raise ValueError("unexpected site order")
        _, future = pending.popleft()
        result = read(row) if future is None else future.result()
        submit()
        return result

    try:
        for _ in range(depth):
            submit()
        yield take
        if pending:
            raise ValueError("unconsumed sites")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
