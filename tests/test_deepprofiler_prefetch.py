from threading import Event, get_ident

import pytest

from models.deepprofiler.prefetch import prefetch_sites


def test_bounded_overlap_and_order():
    ready = Event()
    rows = [object() for _ in range(5)]
    submitted = []

    def source():
        for row in rows:
            submitted.append(row)
            yield row

    def read(row):
        if row is rows[0]:
            assert ready.wait(3)
        if row is rows[1]:
            ready.set()
        return row

    with prefetch_sites(source(), read, depth=2) as take:
        assert submitted == rows[:2]
        assert [take(row) for row in rows] == rows


def test_thread_bound_read_and_ordered_failure():
    caller = get_ident()
    rows = [object(), object()]

    def read(row):
        if row is rows[0]:
            return get_ident()
        raise ValueError("invalid proof")

    with pytest.raises(ValueError, match="invalid proof"):
        with prefetch_sites(
            rows, read, can_prefetch=lambda row: row is rows[1]
        ) as take:
            assert take(rows[0]) == caller
            take(rows[1])


def test_reject_wrong_order_and_incomplete_consumption():
    with pytest.raises(ValueError, match="unexpected site order"):
        with prefetch_sites([{}], dict) as take:
            take({})
    with pytest.raises(ValueError, match="unconsumed sites"):
        with prefetch_sites([{}], dict):
            pass
    with prefetch_sites([], dict):
        pass
