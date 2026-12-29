"""Zero-dependency HTTP client connecting an agent runner to ``robomurphy.serve``."""

from __future__ import annotations

import json
import urllib.error
import urllib.request


class ToolTransportError(RuntimeError):
    """Transport or protocol error talking to the RoboMurphy robot server."""


class RobotClient:
    """Direct HTTP client for a local or network-reachable ``robomurphy.serve`` instance."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8510, timeout: float = 240.0):
        self.host = str(host)
        self.port = int(port)
        self.timeout = float(timeout)
        self.url = f"http://{self.host}:{self.port}/"
        # Bypass system HTTP proxies for direct loopback/LAN robot RPC calls
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, tool: str, arguments: dict) -> dict:
        payload = json.dumps({"tool": tool, "arguments": arguments}).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status != 200:
                    raise ToolTransportError(f"HTTP {resp.status}: {body[:400]}")
                return json.loads(body)
        except urllib.error.HTTPError as err:
            err_body = err.read().decode("utf-8", errors="replace") if err.fp else str(err)
            raise ToolTransportError(f"HTTP {err.code}: {err_body[:400]}") from err
        except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError, ValueError) as err:
            raise ToolTransportError(f"Robot API call to {self.url} failed: {err}") from err

    def close(self) -> None:
        pass


# Backwards-friendly alias
RemoteRobot = RobotClient
