"""Starting and stopping the batch window's HTTP server (#32).

``_stop_http_server`` is called on a stand-in object with ``update_ui=False``,
so no window, display or ``QApplication`` is needed. Each stop runs in a
helper thread with a timeout, so a regression fails the test instead of
hanging the suite.
"""

from __future__ import annotations

import threading
import types
import urllib.request
from collections.abc import Callable
from typing import Any

import pytest

import app as web_app

HOST = "127.0.0.1"
STOP_TIMEOUT = 5.0


@pytest.fixture(params=["qt", "tk"])
def window_cls(request: pytest.FixtureRequest) -> type:
    if request.param == "qt":
        pytest.importorskip("PySide6")
        from sharp_local_batch.gui_qt import SharpBatchQtWindow

        return SharpBatchQtWindow
    pytest.importorskip("tkinter")
    from sharp_local_batch.gui import SharpBatchGui

    return SharpBatchGui


def _start(target: Callable[[Any], None]) -> types.SimpleNamespace:
    """Bind a server on a free port and run ``target(httpd)`` in a thread."""
    httpd = web_app.create_wsgi_server(HOST, 0)
    thread = threading.Thread(target=target, args=(httpd,), daemon=True)
    thread.start()
    return types.SimpleNamespace(
        _srv_httpd=httpd,
        _srv_thread=thread,
        _srv_running=True,
        _lan_after_stop=None,
        port=httpd.server_port,
    )


def _stop_in_thread(window_cls: type, state: types.SimpleNamespace) -> threading.Event:
    done = threading.Event()

    def _stop() -> None:
        window_cls._stop_http_server(state, update_ui=False)
        done.set()

    threading.Thread(target=_stop, daemon=True).start()
    return done


def _assert_stopped(state: types.SimpleNamespace, thread: threading.Thread) -> None:
    assert state._srv_httpd is None
    assert state._srv_thread is None
    assert state._srv_running is False
    thread.join(STOP_TIMEOUT)
    assert not thread.is_alive()
    # The port is free again: a new server binds it.
    web_app.create_wsgi_server(HOST, state.port).server_close()


def _get(port: int) -> int:
    with urllib.request.urlopen(f"http://{HOST}:{port}/", timeout=10) as resp:
        return resp.status


def test_server_can_be_restarted_on_the_same_port() -> None:
    port = 0
    for _ in range(2):
        httpd = web_app.create_wsgi_server(HOST, port)
        port = httpd.server_port
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        assert _get(port) == 200
        httpd.shutdown()
        httpd.server_close()
        thread.join(STOP_TIMEOUT)
        assert not thread.is_alive()


def test_stop_shuts_down_a_running_server(window_cls: type) -> None:
    state = _start(lambda httpd: httpd.serve_forever())
    assert _get(state.port) == 200
    thread = state._srv_thread

    assert _stop_in_thread(window_cls, state).wait(STOP_TIMEOUT)
    _assert_stopped(state, thread)


def test_stop_returns_when_the_server_thread_is_gone(window_cls: type) -> None:
    # The thread ends without ever reaching serve_forever(); shutdown()
    # would wait for it forever.
    state = _start(lambda httpd: None)
    thread = state._srv_thread
    thread.join(STOP_TIMEOUT)

    assert _stop_in_thread(window_cls, state).wait(STOP_TIMEOUT)
    _assert_stopped(state, thread)


def test_stop_before_serve_forever_waits_for_the_loop(window_cls: type) -> None:
    # Stop pressed while the thread is alive but has not entered
    # serve_forever() yet: shutdown() waits until the loop starts, then the
    # loop exits at once.
    release = threading.Event()

    def _run(httpd: Any) -> None:
        release.wait(STOP_TIMEOUT)
        httpd.serve_forever()

    state = _start(_run)
    thread = state._srv_thread
    done = _stop_in_thread(window_cls, state)
    assert not done.wait(0.2)

    release.set()
    assert done.wait(STOP_TIMEOUT)
    _assert_stopped(state, thread)
