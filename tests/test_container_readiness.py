"""Podman can forward TCP before the Python model server has imported."""

import threading
import time

import pynng
import pytest

from nahual.containers import wait_for_server


def test_readiness_waits_for_delayed_nng_server_without_sending_requests(tmp_path):
    address = f"ipc://{tmp_path}/ready.ipc"
    with pynng.Rep0(recv_timeout=30) as server:

        def start():
            time.sleep(0.05)
            server.listen(address)

        thread = threading.Thread(target=start)
        thread.start()
        try:
            wait_for_server(address, timeout_seconds=3)
        finally:
            thread.join(timeout=3)
        assert not thread.is_alive()
        with pytest.raises(pynng.Timeout):
            server.recv()  # The readiness probe must not mutate model state.


def test_readiness_is_bounded(tmp_path):
    with pytest.raises(TimeoutError, match="No NNG server became ready"):
        wait_for_server(f"ipc://{tmp_path}/missing.ipc", timeout_seconds=0.02)


@pytest.mark.parametrize("timeout", [-1, float("inf"), float("nan")])
def test_readiness_rejects_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="finite and non-negative"):
        wait_for_server("ipc:///unused", timeout)


def test_readiness_can_be_disabled():
    wait_for_server("ipc:///unused", 0)


def test_readiness_reports_invalid_endpoint():
    with pytest.raises(RuntimeError, match="Cannot connect to NNG server"):
        wait_for_server("not-a-valid-endpoint", 0.02)
