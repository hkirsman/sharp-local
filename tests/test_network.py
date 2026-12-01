"""The network address the batch window shows for the HTTP server (network.py).

No real interfaces are read: `ifconfig` / `ip` output, the platform and the
default-route lookup are stand-ins, so the results do not depend on the
machine running the tests.
"""

from __future__ import annotations

import ctypes
import socket
import subprocess
import sys
import types
from typing import Any

import pytest

from sharp_local_batch import network

# macOS: Wi-Fi, Ethernet, a VPN (utun, ipsec), the VM bridge and loopback.
MAC_IFCONFIG = """\
lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST> mtu 16384
\tinet 127.0.0.1 netmask 0xff000000
\tinet6 ::1 prefixlen 128
anpi0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 172.16.5.5 netmask 0xffff0000 broadcast 172.16.255.255
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tether 3c:22:fb:00:00:01
\tinet6 fe80::1c2b:aaaa:bbbb:cccc%en0 prefixlen 64 secured scopeid 0xb
\tinet 192.168.1.103 netmask 0xffffff00 broadcast 192.168.1.255
utun4: flags=8051<UP,POINTOPOINT,RUNNING,MULTICAST> mtu 1380
\tinet 10.8.0.2 --> 10.8.0.2 netmask 0xffffff00
ipsec0: flags=8051<UP,POINTOPOINT,RUNNING,MULTICAST> mtu 1400
\tinet 10.1.2.3 --> 10.1.2.3 netmask 0xffffffff
bridge100: flags=8a63<UP,BROADCAST,SMART,RUNNING,ALLMULTI,SIMPLEX,MULTICAST> mtu 1500
\tinet 192.168.64.1 netmask 0xffffff00 broadcast 192.168.64.255
en5: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 10.0.0.20 netmask 0xffffff00 broadcast 10.0.0.255
"""

# Old Linux net-tools: "inet addr:" and no colon after the interface name.
LINUX_OLD_IFCONFIG = """\
docker0   Link encap:Ethernet  HWaddr 02:42:00:00:00:01
          inet addr:172.17.0.1  Bcast:172.17.255.255  Mask:255.255.0.0

eth0      Link encap:Ethernet  HWaddr 52:54:00:00:00:01
          inet addr:192.168.0.42  Bcast:192.168.0.255  Mask:255.255.255.0

lo        Link encap:Local Loopback
          inet addr:127.0.0.1  Mask:255.0.0.0
"""

IP_ADDR = """\
1: lo    inet 127.0.0.1/8 scope host lo\\       valid_lft forever preferred_lft forever
2: wlp2s0    inet 192.168.1.20/24 brd 192.168.1.255 scope global dynamic wlp2s0\\       valid_lft 86000sec
3: tailscale0    inet 100.101.102.103/32 scope global tailscale0\\       valid_lft forever
4: docker0    inet 172.17.0.1/16 brd 172.17.255.255 scope global docker0\\       valid_lft forever
"""


class FakeCommands:
    """Stands in for `shutil.which`, `os.path.exists` and `subprocess.run`."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        which: dict[str, str],
        existing: tuple[str, ...] = (),
        stdout: str = "",
        error: Exception | None = None,
    ) -> None:
        self.calls: list[list[str]] = []
        self.stdout = stdout
        self.error = error
        monkeypatch.setattr(network.shutil, "which", lambda name: which.get(name))
        monkeypatch.setattr(network.os.path, "exists", lambda p: p in existing)
        monkeypatch.setattr(network.subprocess, "run", self._run)

    def _run(self, cmd: list[str], **kwargs: Any) -> Any:
        self.calls.append(cmd)
        if self.error is not None:
            raise self.error
        return types.SimpleNamespace(stdout=self.stdout)


@pytest.mark.parametrize(
    ("ip", "expected"),
    [
        ("192.168.1.103", True),
        ("10.0.0.20", True),
        ("172.16.5.5", True),
        ("127.0.0.1", False),  # loopback
        ("169.254.10.1", False),  # link-local
        ("8.8.8.8", False),  # public
        ("100.101.102.103", False),  # carrier-grade NAT (Tailscale)
        ("fd00::1", False),  # IPv6
        ("not an address", False),
        ("", False),
    ],
)
def test_is_lan(ip: str, expected: bool) -> None:
    assert network._is_lan(ip) is expected


def test_reads_macos_ifconfig(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCommands(monkeypatch, which={"ifconfig": "/sbin/ifconfig"}, stdout=MAC_IFCONFIG)
    assert network._interface_addresses() == [
        ("lo0", "127.0.0.1"),
        ("anpi0", "172.16.5.5"),
        ("en0", "192.168.1.103"),
        ("utun4", "10.8.0.2"),
        ("ipsec0", "10.1.2.3"),
        ("bridge100", "192.168.64.1"),
        ("en5", "10.0.0.20"),
    ]
    assert fake.calls == [["/sbin/ifconfig"]]


def test_reads_old_linux_ifconfig(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeCommands(monkeypatch, which={"ifconfig": "/sbin/ifconfig"}, stdout=LINUX_OLD_IFCONFIG)
    assert network._interface_addresses() == [
        ("docker0", "172.17.0.1"),
        ("eth0", "192.168.0.42"),
        ("lo", "127.0.0.1"),
    ]


def test_finds_ifconfig_outside_a_short_path(monkeypatch: pytest.MonkeyPatch) -> None:
    # The packaged app can start without /sbin on PATH.
    fake = FakeCommands(monkeypatch, which={}, existing=("/sbin/ifconfig",), stdout=MAC_IFCONFIG)
    assert ("en0", "192.168.1.103") in network._interface_addresses()
    assert fake.calls == [["/sbin/ifconfig"]]


def test_uses_ip_without_ifconfig(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCommands(monkeypatch, which={"ip": "/usr/sbin/ip"}, stdout=IP_ADDR)
    assert network._interface_addresses() == [
        ("lo", "127.0.0.1"),
        ("wlp2s0", "192.168.1.20"),
        ("tailscale0", "100.101.102.103"),
        ("docker0", "172.17.0.1"),
    ]
    assert fake.calls == [["ip", "-4", "-o", "addr", "show"]]


def test_no_tool_gives_no_addresses(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCommands(monkeypatch, which={})
    assert network._interface_addresses() == []
    assert fake.calls == []


@pytest.mark.parametrize(
    "error", [OSError("permission denied"), subprocess.TimeoutExpired("ifconfig", 3)]
)
def test_failing_tool_gives_no_addresses(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    FakeCommands(monkeypatch, which={"ifconfig": "/sbin/ifconfig"}, error=error)
    assert network._interface_addresses() == []


@pytest.fixture
def unix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(network, "sys", types.SimpleNamespace(platform="darwin"))


def _no_default_route(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail() -> str | None:
        raise AssertionError("the default route should not be needed")

    monkeypatch.setattr(network, "_default_route_address", _fail)


def test_lan_addresses_skip_vpn_and_put_wifi_first(
    monkeypatch: pytest.MonkeyPatch, unix: None
) -> None:
    FakeCommands(monkeypatch, which={"ifconfig": "/sbin/ifconfig"}, stdout=MAC_IFCONFIG)
    _no_default_route(monkeypatch)
    # Wi-Fi and Ethernet first, then the rest; VPN, bridge and loopback skipped.
    assert network.lan_addresses() == ["192.168.1.103", "10.0.0.20", "172.16.5.5"]


def test_lan_addresses_drop_duplicates_and_non_lan(
    monkeypatch: pytest.MonkeyPatch, unix: None
) -> None:
    monkeypatch.setattr(
        network,
        "_interface_addresses",
        lambda: [
            ("en0", "169.254.3.4"),
            ("en0", "192.168.1.103"),
            ("en1", "192.168.1.103"),
            ("en2", "8.8.8.8"),
        ],
    )
    _no_default_route(monkeypatch)
    assert network.lan_addresses() == ["192.168.1.103"]


@pytest.mark.parametrize(
    ("interfaces", "route", "expected"),
    [
        # Only a VPN listed: the default route, unless it is the VPN's own address.
        ([("utun4", "10.8.0.2")], "192.168.1.50", ["192.168.1.50"]),
        ([("utun4", "10.8.0.2")], "10.8.0.2", []),
        ([("utun4", "10.8.0.2")], None, []),
        # No interface list at all (no ifconfig or ip): the default route as it is.
        ([], "192.168.1.50", ["192.168.1.50"]),
        ([], "10.8.0.2", ["10.8.0.2"]),
    ],
)
def test_lan_addresses_fall_back_to_the_default_route(
    monkeypatch: pytest.MonkeyPatch,
    unix: None,
    interfaces: list[tuple[str, str]],
    route: str | None,
    expected: list[str],
) -> None:
    monkeypatch.setattr(network, "_interface_addresses", lambda: interfaces)
    monkeypatch.setattr(network, "_default_route_address", lambda: route)
    assert network.lan_addresses() == expected


def _windows(
    monkeypatch: pytest.MonkeyPatch,
    ips: tuple[str, ...] | None,
    physical: list[str] | None = None,
) -> None:
    """Windows, where the host name resolves to [ips] (None: the lookup fails).

    [physical] is what the network card list gives; None, it cannot be read.
    """
    monkeypatch.setattr(network, "sys", types.SimpleNamespace(platform="win32"))
    monkeypatch.setattr(network, "_windows_physical_addresses", lambda: physical)
    monkeypatch.setattr(network.socket, "gethostname", lambda: "pc")

    def _getaddrinfo(host: str, port: Any, family: int) -> list[tuple[Any, ...]]:
        assert (host, family) == ("pc", socket.AF_INET)
        if ips is None:
            raise socket.gaierror("no such host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in ips]

    monkeypatch.setattr(network.socket, "getaddrinfo", _getaddrinfo)


def test_lan_addresses_on_windows_resolve_the_host_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _windows(monkeypatch, ("192.168.1.7", "127.0.0.1", "192.168.1.7", "10.0.0.3"))
    monkeypatch.setattr(network, "_default_route_address", lambda: None)
    assert network.lan_addresses() == ["192.168.1.7", "10.0.0.3"]


def test_lan_addresses_on_windows_put_the_sending_address_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # VPN and virtual adapters listed before Wi-Fi: Wi-Fi, the address Windows sends
    # from, still comes first, so the three the window shows include it.
    _windows(monkeypatch, ("10.5.0.2", "172.20.0.1", "172.21.0.1", "192.168.1.7"))
    monkeypatch.setattr(network, "_default_route_address", lambda: "192.168.1.7")
    assert network.lan_addresses()[:3] == ["192.168.1.7", "10.5.0.2", "172.20.0.1"]


def test_lan_addresses_on_windows_without_the_host_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _windows(monkeypatch, None)
    monkeypatch.setattr(network, "_default_route_address", lambda: "192.168.1.7")
    assert network.lan_addresses() == ["192.168.1.7"]


def test_lan_addresses_on_windows_list_only_network_cards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Hyper-V's Default Switch and a VPN resolve from the host name too; only the Wi-Fi
    # card is listed.
    _windows(monkeypatch, ("172.27.192.1", "10.5.0.2", "192.168.1.129"), ["192.168.1.129"])
    monkeypatch.setattr(network, "_default_route_address", lambda: "10.5.0.2")
    assert network.lan_addresses() == ["192.168.1.129"]


def test_lan_addresses_on_windows_put_the_card_in_use_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _windows(monkeypatch, (), ["192.168.1.20", "192.168.1.129"])
    monkeypatch.setattr(network, "_default_route_address", lambda: "192.168.1.129")
    assert network.lan_addresses() == ["192.168.1.129", "192.168.1.20"]


@pytest.mark.parametrize("physical", [None, [], ["169.254.31.202"]])
def test_lan_addresses_on_windows_fall_back_to_the_host_name(
    monkeypatch: pytest.MonkeyPatch, physical: list[str] | None
) -> None:
    # The card list cannot be read, is empty, or has only a link-local address.
    _windows(monkeypatch, ("172.27.192.1", "192.168.1.129"), physical)
    monkeypatch.setattr(network, "_default_route_address", lambda: "192.168.1.129")
    assert network.lan_addresses() == ["192.168.1.129", "172.27.192.1"]


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows API structs")
def test_windows_card_list_reads() -> None:
    assert ctypes.sizeof(network._IfRow2) == 1352
    found = network._windows_physical_addresses()
    assert found is not None
    assert all(socket.inet_aton(ip) for ip in found)


def test_server_status_local_only(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail() -> list[str]:
        raise AssertionError("no address lookup when the network is off")

    monkeypatch.setattr(network, "lan_addresses", _fail)
    assert network.server_status(8765, False) == (
        "127.0.0.1",
        "Server running at http://127.0.0.1:8765",
    )


def test_server_status_network_lists_up_to_three(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        network,
        "lan_addresses",
        lambda: ["192.168.1.103", "10.0.0.20", "172.16.5.5", "192.168.2.9"],
    )
    host, status = network.server_status(8765, True)
    assert host == "0.0.0.0"
    assert status.splitlines() == [
        "Server running at http://127.0.0.1:8765",
        "Network address: http://192.168.1.103:8765 or http://10.0.0.20:8765"
        " or http://172.16.5.5:8765",
    ]


def test_server_status_network_without_address(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(network, "lan_addresses", lambda: [])
    host, status = network.server_status(9000, True)
    assert host == "0.0.0.0"
    local, hint = status.splitlines()
    assert local == "Server running at http://127.0.0.1:9000"
    assert hint.startswith("Network address: none found.")


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "[::]"])
def test_bind_all_hosts(host: str) -> None:
    # app.py logs the network address for these --host values.
    assert host in network.BIND_ALL_HOSTS
    assert "127.0.0.1" not in network.BIND_ALL_HOSTS
