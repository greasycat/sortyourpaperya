"""The library page on other devices: which networks may reach it, and where.

Off unless asked for. When it is on the server listens on every address, so that
a network which comes up later or changes needs no restart, and `Door` turns
away whatever did not arrive over a network that was named. Nothing here says
who may see the library: that still takes the token (`webapp`).

Tailscale encrypts what passes over it. A local network does not, and the page
is plain HTTP, so there the token and the documents can be read by whoever can
listen in.
"""

from __future__ import annotations

import socket
from enum import Enum
from ipaddress import IPv4Network, ip_address
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # every command imports this, and few serve a page
    from starlette.requests import Request


class Network(str, Enum):
    LAN = "lan"
    TAILSCALE = "tailscale"


RANGES = {
    Network.LAN: [
        IPv4Network(block) for block in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    ],
    Network.TAILSCALE: [IPv4Network("100.64.0.0/10")],
}

NAMES = {Network.LAN: "the local network", Network.TAILSCALE: "Tailscale"}

# Somewhere each network would carry a packet to: Tailscale's own resolver, and
# an address set aside for documentation, which goes by the default route.
_BEYOND = {Network.TAILSCALE: "100.100.100.100", Network.LAN: "192.0.2.1"}


def _on(network: Network, address: str) -> bool:
    try:
        return any(ip_address(address) in block for block in RANGES[network])
    except ValueError:
        return False


def own_address(network: Network) -> str | None:
    """This machine's address on a network, or None when it is not on it."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            # Sends nothing: it has the kernel choose the address to send from.
            probe.connect((_BEYOND[network], 9))
            address = probe.getsockname()[0]
        except OSError:
            return None
    return address if _on(network, address) else None


def is_away(request: Request) -> bool:
    """Whether a request came to an address other machines can reach."""
    return request.scope["server"][0] != "127.0.0.1"


class Door:
    """Turns away requests from networks that were not named, and for other names.

    The second because a page elsewhere can point a name of its own at an
    address of ours, and would then be let read what is served here. It cannot
    do that with a bare address, nor with a name only this network gives out.
    """

    def __init__(self, app, *, networks: tuple[Network, ...] = ()) -> None:
        self.app = app
        self.networks = networks

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        from starlette.responses import PlainTextResponse

        here = scope["server"][0]
        there = scope["client"][0] if scope.get("client") else ""
        name = dict(scope["headers"]).get(b"host", b"").decode("latin-1").partition(":")[0]
        local = here == "127.0.0.1"
        answer = self.app
        if not local and not any(_on(one, here) and _on(one, there) for one in self.networks):
            answer = PlainTextResponse("not shared with this network", status_code=403)
        elif name != here and (local or not _own_name(name.lower())):
            answer = PlainTextResponse("Invalid host header", status_code=400)
        await answer(scope, receive, send)


def _own_name(name: str) -> bool:
    """`machine`, `machine.local`, or `machine.<tailnet>.ts.net`."""
    mine = socket.gethostname().partition(".")[0].lower()
    first, _, rest = name.partition(".")
    return first == mine and (rest in ("", "local") or rest.endswith(".ts.net"))
