"""HTTP client for URLs a user chose (SSRF protection).

`public_client` refuses anything but http(s) to a public address. The name is
resolved in the transport, every address it returns is checked, and the
connection is then made to one of those addresses (keeping the Host header and
the TLS name), so a second DNS answer can't swap in another one. Redirects pass
through the same transport, so each hop is checked again. Proxy environment
variables are ignored: a proxy would resolve the name itself, past the check."""

import ipaddress
import socket
from typing import Any

import httpx

from studio_api.settings import get_settings

MAX_REDIRECTS = 5

_GLOBAL_UNICAST_V6 = ipaddress.ip_network("2000::/3")
# DNS64 networks answer with these for IPv4-only hosts (RFC 6052).
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
# A public-looking address that is the cloud platform itself (Azure).
_PLATFORM_ADDRESSES = {ipaddress.ip_address("168.63.129.16")}


class BlockedURLError(httpx.RequestError):
    """The URL may not be fetched. The message is safe to show to the user."""


def is_public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip in _NAT64:
        ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)  # where it really goes
    if isinstance(ip, ipaddress.IPv6Address):
        # Outside 2000::/3 lie loopback, link-local, unique-local, multicast
        # and IPv4-mapped; 6to4 wraps an arbitrary IPv4 address.
        return ip in _GLOBAL_UNICAST_V6 and ip.is_global and ip.sixtofour is None
    return (
        ip.is_global
        and not ip.is_multicast
        and not ip.is_reserved
        and ip not in _PLATFORM_ADDRESSES
    )


def _resolve(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(str(info[4][0]) for info in infos))


class _PublicOnlyTransport(httpx.BaseTransport):
    def __init__(self) -> None:
        # No keep-alive: a pooled connection is keyed by address, and another
        # host name on the same address must do its own TLS handshake.
        self._inner = httpx.HTTPTransport(
            trust_env=False, limits=httpx.Limits(max_keepalive_connections=0)
        )

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        if url.scheme not in ("http", "https") or not url.host:
            raise BlockedURLError("Only http and https URLs can be fetched.", request=request)
        host = url.raw_host.decode("ascii")
        try:
            addresses = _resolve(host, url.port or (443 if url.scheme == "https" else 80))
        except (OSError, UnicodeError):
            raise BlockedURLError("Could not resolve the host.", request=request) from None
        if not get_settings().fetch_allow_private_hosts and not all(
            is_public_address(a) for a in addresses
        ):
            raise BlockedURLError(
                "The URL does not point to a public address.", request=request
            )
        error: httpx.ConnectError | None = None
        for address in addresses:
            pinned = httpx.Request(
                request.method,
                url.copy_with(host=address),
                headers=request.headers,  # Host still names the original host
                stream=request.stream,
                extensions={**request.extensions, "sni_hostname": host},
            )
            try:
                response = self._inner.handle_request(pinned)
            except httpx.ConnectError as exc:
                error = exc
            else:
                return _without_redirect_body(response)
        assert error is not None  # getaddrinfo never returns an empty list
        raise error

    def close(self) -> None:
        self._inner.close()


def _without_redirect_body(response: httpx.Response) -> httpx.Response:
    """httpx reads a redirect's whole body, decompressing it with no limit,
    before following it. Nothing needs that body, so it is never read."""
    if not response.has_redirect_location:
        return response
    response.close()
    headers = response.headers.copy()
    for name in ("content-encoding", "content-length", "transfer-encoding"):
        headers.pop(name, None)
    return httpx.Response(
        response.status_code, headers=headers, content=b"", extensions=response.extensions
    )


def public_client(**kwargs: Any) -> httpx.Client:
    """An httpx.Client that follows redirects, but only to public addresses."""
    return httpx.Client(
        transport=_PublicOnlyTransport(),
        follow_redirects=True,
        max_redirects=MAX_REDIRECTS,
        trust_env=False,
        **kwargs,
    )
