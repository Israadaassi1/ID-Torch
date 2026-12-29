"""SSRF protection for user-chosen URLs (safe_http.py). No network: DNS is
faked, and a local server stands in for both the public and the private host."""

import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from studio_api import safe_http
from studio_api.datasets import fetch
from studio_api.safe_http import BlockedURLError, is_public_address, public_client
from studio_api.settings import get_settings

PUBLIC = "93.184.216.34"


@pytest.fixture(autouse=True)
def _private_hosts_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    # Whatever a developer's .env says.
    monkeypatch.setattr(get_settings(), "fetch_allow_private_hosts", False)


def _dns(monkeypatch: pytest.MonkeyPatch, table: dict[str, list[list[str]]]) -> list[str]:
    """Fake resolution. Each name has one answer per lookup, the last repeating."""
    looked_up: list[str] = []

    def resolve(host: str, port: int) -> list[str]:
        looked_up.append(host)
        if host not in table:
            return [host]  # a literal address
        answers = table[host]
        return answers.pop(0) if len(answers) > 1 else answers[0]

    monkeypatch.setattr(safe_http, "_resolve", resolve)
    return looked_up


class _Recorder(httpx.BaseTransport):
    """Stands in for the network under the guard: records what would be dialled."""

    def __init__(self, replies: dict[str, str] | None = None) -> None:
        self.seen: list[httpx.Request] = []
        self.replies = replies or {}

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        location = self.replies.get(request.headers["host"])
        if location:
            return httpx.Response(302, headers={"location": location})
        return httpx.Response(200, content=b"a,b\n1,2\n")


def _client(recorder: _Recorder) -> httpx.Client:
    client = public_client()
    client._transport._inner = recorder  # type: ignore[attr-defined]
    return client


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "127.5.5.5",
        "0.0.0.0",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "100.100.100.200",
        "192.0.0.192",
        "198.18.0.1",
        "224.0.0.1",
        "239.255.255.250",
        "240.0.0.1",
        "255.255.255.255",
        "168.63.129.16",
        "::",
        "::1",
        "fe80::1",
        "fe80::1%eth0",
        "fc00::1",
        "fd00:ec2::254",
        "ff02::1",
        "::ffff:127.0.0.1",
        "::ffff:93.184.216.34",
        "64:ff9b::7f00:1",
        "64:ff9b::a9fe:a9fe",  # NAT64 of 169.254.169.254
        "64:ff9b::a00:1",
        "64:ff9b:1::5db8:d822",  # the local-use NAT64 prefix
        "2002:7f00:1::1",
        "2001::1",
        "2001:db8::1",
    ],
)
def test_non_public_addresses_are_refused(address: str) -> None:
    assert not is_public_address(address)


@pytest.mark.parametrize(
    "address", [PUBLIC, "8.8.8.8", "2606:4700:4700::1111", "64:ff9b::8c52:7904"]
)
def test_public_addresses_are_accepted(address: str) -> None:
    assert is_public_address(address)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:6379/x.csv",
        "http://[::1]:9000/x.csv",
        "http://169.254.169.254/latest/meta-data",
        "http://internal.test/x.csv",
        "http://mixed.test/x.csv",
        "ftp://public.test/x.csv",
        "file:///etc/passwd",
    ],
)
def test_a_url_that_is_not_public_is_never_dialled(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    _dns(
        monkeypatch,
        {
            "internal.test": [["10.1.2.3"]],
            "mixed.test": [[PUBLIC, "127.0.0.1"]],  # one bad address is enough
            "public.test": [[PUBLIC]],
        },
    )
    recorder = _Recorder()
    with _client(recorder) as client, pytest.raises(httpx.HTTPError):
        client.get(url)
    assert recorder.seen == []


@pytest.mark.parametrize(
    "host", ["localhost", "2130706433", "0x7f.1", "127.1"], ids=lambda h: str(h)
)
def test_real_resolution_of_loopback_spellings_is_refused(host: str) -> None:
    """Through the OS resolver: odd spellings are judged by what they resolve to."""
    recorder = _Recorder()
    with _client(recorder) as client, pytest.raises(BlockedURLError):
        client.get(f"http://{host}/x.csv")
    assert recorder.seen == []


def test_the_checked_address_is_dialled_with_the_original_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    looked_up = _dns(monkeypatch, {"data.test": [[PUBLIC], ["127.0.0.1"]]})
    recorder = _Recorder()
    with _client(recorder) as client:
        assert client.get("https://data.test/x.csv").status_code == 200

    (sent,) = recorder.seen
    assert sent.url.host == PUBLIC  # no second lookup could swap it
    assert sent.headers["host"] == "data.test"
    assert sent.extensions["sni_hostname"] == "data.test"
    assert looked_up == ["data.test"]


@pytest.mark.parametrize(
    "location", ["http://internal.test/secret", "http://169.254.169.254/", "file:///etc/passwd"]
)
def test_every_redirect_hop_is_checked(monkeypatch: pytest.MonkeyPatch, location: str) -> None:
    _dns(monkeypatch, {"data.test": [[PUBLIC]], "internal.test": [["192.168.0.9"]]})
    recorder = _Recorder({"data.test": location})
    with _client(recorder) as client, pytest.raises(httpx.HTTPError):
        client.get("http://data.test/x.csv")
    assert [r.url.host for r in recorder.seen] == [PUBLIC]


def test_rebinding_between_hops_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _dns(monkeypatch, {"data.test": [[PUBLIC], ["127.0.0.1"]]})
    recorder = _Recorder({"data.test": "/again.csv"})
    with _client(recorder) as client, pytest.raises(BlockedURLError):
        client.get("http://data.test/x.csv")
    assert len(recorder.seen) == 1


def test_redirects_are_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    _dns(monkeypatch, {"data.test": [[PUBLIC]]})
    recorder = _Recorder({"data.test": "/loop"})
    with _client(recorder) as client, pytest.raises(httpx.TooManyRedirects):
        client.get("http://data.test/x.csv")
    assert len(recorder.seen) == safe_http.MAX_REDIRECTS + 1


def test_proxy_variables_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
    with public_client() as client:
        assert client._mounts == {}


# --- Over a real socket -------------------------------------------------------


@pytest.fixture
def local_server() -> Iterator[tuple[int, list[str]]]:
    hosts: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            hosts.append(self.headers["host"])
            self.send_response(200)
            self.send_header("content-type", "text/csv")
            self.send_header("content-length", "8")
            self.end_headers()
            self.wfile.write(b"a,b\n1,2\n")

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], hosts
    server.shutdown()
    server.server_close()


def test_download_refuses_a_local_server(
    local_server: tuple[int, list[str]], tmp_path: Path
) -> None:
    port, hosts = local_server
    with pytest.raises(BlockedURLError) as refused:
        fetch._download_url_sync(f"http://127.0.0.1:{port}/x.csv", tmp_path)
    assert hosts == []
    assert fetch._fetch_failure(refused.value) == "The URL does not point to a public address."


def test_the_setting_allows_private_hosts_and_the_name_is_kept(
    monkeypatch: pytest.MonkeyPatch, local_server: tuple[int, list[str]], tmp_path: Path
) -> None:
    port, hosts = local_server
    monkeypatch.setattr(get_settings(), "fetch_allow_private_hosts", True)
    # A name only the fake resolver knows: the connection must use its answer.
    _dns(monkeypatch, {"data.test": [["127.0.0.1"]]})

    path = fetch._download_url_sync(f"http://data.test:{port}/x.csv", tmp_path)

    assert path.read_bytes() == b"a,b\n1,2\n"
    assert hosts == [f"data.test:{port}"]


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError("[Errno 111] Connection refused 10.0.0.7:5432"),
        httpx.ReadTimeout("timed out reading from 10.0.0.7"),
    ],
)
def test_the_failure_message_repeats_no_transport_detail(error: httpx.HTTPError) -> None:
    assert "10.0.0.7" not in fetch._fetch_failure(error)


def test_resolution_failure_is_a_plain_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(host: str, port: int) -> list[str]:
        raise socket.gaierror(11001, "getaddrinfo failed for internal resolver 10.0.0.53")

    monkeypatch.setattr(safe_http, "_resolve", fail)
    with public_client() as client, pytest.raises(BlockedURLError) as refused:
        client.get("http://nope.test/x.csv")
    assert str(refused.value) == "Could not resolve the host."


def test_the_body_of_a_redirect_is_never_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """httpx reads (and decompresses) a redirect's body before following it."""
    _dns(monkeypatch, {"a.example": [["93.184.216.34"]]})

    def body() -> Iterator[bytes]:
        raise AssertionError("the redirect body was read")
        yield b""

    def answer(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            headers = {"Location": "/end", "Content-Encoding": "gzip, gzip"}
            return httpx.Response(302, headers=headers, content=body())
        return httpx.Response(200, content=iter([b"done"]))

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", answer)
    with public_client() as client:
        assert client.get("http://a.example/start").content == b"done"

