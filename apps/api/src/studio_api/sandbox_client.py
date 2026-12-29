"""Stands in for `docker run` in broker mode: `sandbox_runner` starts this file
as `python -I sandbox_client.py`, with the request in the environment. It hands
its own stdin, stdout and stderr to the broker (`sandbox_broker`), waits, and
exits with the sandbox's exit code. Standard library only."""

import json
import os
import socket
import sys

# The request, plus "socket". In the environment, not argv: the sandbox's
# variables must not show up in a process list.
REQUEST_VAR = "STUDIO_SANDBOX_REQUEST"
# Starts the one line on stderr when there is no exit code to report, with 125.
ERROR_PREFIX = "studio-sandbox-broker: "
_REMOVE_TIMEOUT_SECONDS = 90


def _exchange(path: str, request: object, fds: list[int], timeout: float | None) -> dict[str, int]:
    """Send one request and wait for the reply. Raises RuntimeError."""
    if sys.platform == "win32":
        raise RuntimeError("broker mode needs unix sockets, which Windows Python lacks")
    else:
        data = json.dumps(request).encode()
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as conn:
                conn.settimeout(10)
                conn.connect(path)
                if fds:
                    socket.send_fds(conn, [data], fds)
                else:
                    conn.send(data)
                conn.settimeout(timeout)
                answer = conn.recv(65536)
        except OSError as exc:
            raise RuntimeError(f"cannot talk to the sandbox broker at {path}: {exc}") from exc
        if not answer:
            raise RuntimeError("the sandbox broker went away")
        reply: dict[str, int] = json.loads(answer)
        if "error" in reply:
            raise RuntimeError(f"the sandbox broker refused: {reply['error']}")
        return reply


def remove(path: str, name: str) -> None:
    """Returns once the container is gone. Raises RuntimeError."""
    _exchange(path, {"op": "remove", "name": name}, [], _REMOVE_TIMEOUT_SECONDS)


def main() -> int:
    try:
        request = json.loads(os.environ[REQUEST_VAR])
        path = request.pop("socket")
        stdin = 0 if request.get("stdin") else os.open(os.devnull, os.O_RDONLY)
        return _exchange(path, request, [stdin, 1, 2], None)["exit"]
    except RuntimeError as exc:
        # The leading newline: the sandbox may have left a line unfinished.
        sys.stderr.write(f"\n{ERROR_PREFIX}{' '.join(str(exc).split())}\n")
        return 125


if __name__ == "__main__":
    sys.exit(main())
