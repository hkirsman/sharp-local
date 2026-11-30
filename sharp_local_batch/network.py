"""The addresses other devices on the local network reach this computer at."""

from __future__ import annotations

import ipaddress
import os
import re
import shutil
import socket
import subprocess
import sys

LOOPBACK_HOST = "127.0.0.1"
ALL_INTERFACES_HOST = "0.0.0.0"
BIND_ALL_HOSTS = (ALL_INTERFACES_HOST, "::", "[::]")

# VPNs, tunnels and virtual bridges: a phone on the same Wi-Fi cannot reach their
# addresses, and a VPN is often the default route, so asking "which address would I
# send from" names the wrong one.
_SKIPPED_INTERFACES = (
    "lo", "utun", "ipsec", "ppp", "tun", "tap", "wg", "gif", "stf", "awdl", "llw",
    "bridge", "vmnet", "vboxnet", "docker", "veth", "br-", "virbr", "zt", "tailscale",
)
# Wi-Fi and Ethernet first: macOS en*, Linux eth*/enp*/wlan*/wlp*.
_PHYSICAL_INTERFACES = ("en", "eth", "wlan", "wl")


def _is_lan(ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return addr.version == 4 and addr.is_private and not addr.is_loopback and not addr.is_link_local


def _interface_addresses() -> list[tuple[str, str]]:
    """(interface, IPv4) pairs from `ifconfig`, or `ip` where there is no ifconfig."""
    # The packaged app can start with a short PATH, without /sbin.
    ifconfig = shutil.which("ifconfig") or next(
        (p for p in ("/sbin/ifconfig", "/usr/sbin/ifconfig") if os.path.exists(p)), None
    )
    if ifconfig:
        cmd = [ifconfig]
    elif shutil.which("ip"):
        cmd = ["ip", "-4", "-o", "addr", "show"]
    else:
        return []
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=3, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    pairs: list[tuple[str, str]] = []
    iface = ""
    for line in out.splitlines():
        if cmd[0] != ifconfig:
            # "2: wlan0    inet 192.168.1.20/24 brd ..."
            m = re.match(r"\d+:\s+(\S+)\s+inet\s+([\d.]+)", line)
            if m:
                pairs.append((m.group(1), m.group(2)))
            continue
        # ifconfig: "en0: flags=..." starts a block, "\tinet 192.168.1.20 netmask ..." inside it.
        head = re.match(r"^(\S+?):?\s", line)
        if head and not line[0].isspace():
            iface = head.group(1)
            continue
        m = re.match(r"\s+inet (?:addr:)?([\d.]+)", line)
        if m and iface:
            pairs.append((iface, m.group(1)))
    return pairs


def _default_route_address() -> str | None:
    """The address the system would send from; connecting a UDP socket sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.0.2.1", 9))  # a documentation address, never reached
            return sock.getsockname()[0]
        except OSError:
            return None


def lan_addresses() -> list[str]:
    """This computer's IPv4 addresses on the local network, Wi-Fi and Ethernet first."""
    found: list[str] = []
    # Addresses of VPNs, tunnels and bridges: never shown, even as the last resort.
    skipped: set[str] = set()
    if sys.platform == "win32":
        # No ifconfig; the host name resolves to every adapter's address, VPN adapters
        # included, in no useful order. The address Windows sends from goes first, so the
        # Wi-Fi or Ethernet address is shown even when a VPN adds more. Telling VPN adapters
        # apart would mean parsing ipconfig, whose output follows the system language.
        route = _default_route_address()
        found = [route] if route else []
        try:
            infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
            found += [str(info[4][0]) for info in infos]
        except OSError:
            pass
    else:
        pairs: list[tuple[str, str]] = []
        for iface, ip in _interface_addresses():
            if iface.startswith(_SKIPPED_INTERFACES):
                skipped.add(ip)
            else:
                pairs.append((iface, ip))
        pairs.sort(key=lambda p: 0 if p[0].startswith(_PHYSICAL_INTERFACES) else 1)
        found = [ip for _, ip in pairs]
        if not found:
            # No Wi-Fi or Ethernet address listed, or no list at all (no ifconfig or ip):
            # the address the system sends from, unless a skipped interface has it, as a
            # VPN that takes all traffic does.
            fallback = _default_route_address()
            if fallback and fallback not in skipped:
                found = [fallback]
    unique: list[str] = []
    for ip in found:
        if _is_lan(ip) and ip not in unique:
            unique.append(ip)
    return unique


def server_status(port: int, allow_network: bool) -> tuple[str, str]:
    """The host to bind, and what the batch window shows once the server runs.

    With [allow_network] the status has a second line: the address to enter on another
    device, such as a phone, since 127.0.0.1 there is the device itself.
    """
    local = f"Server running at http://{LOOPBACK_HOST}:{port}"
    if not allow_network:
        return LOOPBACK_HOST, local
    urls = [f"http://{ip}:{port}" for ip in lan_addresses()[:3]]
    if not urls:
        return ALL_INTERFACES_HOST, (
            f"{local}\nNetwork address: none found. "
            "Connect this computer to Wi-Fi or Ethernet, then restart the app."
        )
    return ALL_INTERFACES_HOST, f"{local}\nNetwork address: {' or '.join(urls)}"
