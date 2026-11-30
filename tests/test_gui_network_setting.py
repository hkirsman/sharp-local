"""The batch window's network switch when settings are reset while the server runs (#35).

The switch is greyed out while the server runs and shows how it is bound. Reset
settings then holds the default for the next start, and closing the window saves
that, not the running server's binding.

The methods run on stand-in objects, so no window, display or ``QApplication``
is needed.
"""

from __future__ import annotations

import types

import pytest


class FakeSwitch:
    """Stands in for the Qt checkbox and the Tk variable behind the checkbox."""

    def __init__(self, value: bool) -> None:
        self.value = value

    def isChecked(self) -> bool:  # Qt
        return self.value

    def setChecked(self, value: bool) -> None:  # Qt
        self.value = value

    def get(self) -> bool:  # Tk
        return self.value

    def set(self, value: bool) -> None:  # Tk
        self.value = value


@pytest.fixture(params=["qt", "tk"])
def window_cls(request: pytest.FixtureRequest) -> type:
    if request.param == "qt":
        pytest.importorskip("PySide6")
        from sharp_local_batch.gui_qt import SharpBatchQtWindow

        return SharpBatchQtWindow
    pytest.importorskip("tkinter")
    from sharp_local_batch.gui import SharpBatchGui

    return SharpBatchGui


def _window(window_cls: type, *, on: bool, running: bool) -> types.SimpleNamespace:
    switch = FakeSwitch(on)
    state = types.SimpleNamespace(
        _lan_chk=switch,
        _lan_var=switch,
        _srv_running=running,
        _srv_httpd=None,
        _srv_thread=None,
        _lan_after_stop=None,
    )
    state._set_allow_network = lambda value: window_cls._set_allow_network(state, value)
    return state


def test_reset_while_stopped_turns_the_switch_off(window_cls: type) -> None:
    state = _window(window_cls, on=True, running=False)
    window_cls._set_allow_network(state, False)
    assert state._lan_chk.value is False
    assert window_cls._allow_network_setting(state) is False


def test_reset_while_running_keeps_the_switch_and_saves_the_default(window_cls: type) -> None:
    state = _window(window_cls, on=True, running=True)
    window_cls._set_allow_network(state, False)
    # The greyed-out switch still shows how the running server is bound...
    assert state._lan_chk.value is True
    # ...but closing the window now saves the reset value.
    assert window_cls._allow_network_setting(state) is False


def test_stopping_the_server_applies_the_held_setting(window_cls: type) -> None:
    state = _window(window_cls, on=True, running=True)
    window_cls._set_allow_network(state, False)
    window_cls._stop_http_server(state, update_ui=False)
    assert state._srv_running is False
    assert state._lan_chk.value is False
    assert state._lan_after_stop is None
    assert window_cls._allow_network_setting(state) is False


def test_stopping_without_a_reset_keeps_the_switch(window_cls: type) -> None:
    state = _window(window_cls, on=True, running=True)
    window_cls._stop_http_server(state, update_ui=False)
    assert state._lan_chk.value is True
    assert window_cls._allow_network_setting(state) is True
