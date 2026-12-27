"""Opt-in read-only CDP tab/DOM metadata helper for live desktop productivity.

Strictly disabled unless `enabled=True` (never used in black-box Arena benchmarks).
Only permits loopback hosts and read-only HTTP metadata endpoints (`/json/version`, `/json/list`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class TabInfo:
    """Read-only summary of a Chromium tab exposed over loopback CDP."""

    tab_id: str
    title: str
    url: str
    tab_type: str = "page"


@dataclass(frozen=True)
class DomSummary:
    """Read-only snapshot summary for the active/selected tab."""

    tab_id: str
    title: str
    url: str
    has_debugger_ws: bool


class BrowserCDPHelper:
    """Strictly opt-in, loopback-only, read-only CDP tab/URL inspector."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        host: str = "127.0.0.1",
        port: int = 9222,
        timeout_s: float = 1.5,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        clean_host = (host or "").strip().lower()
        if clean_host not in _LOOPBACK_HOSTS:
            raise ValueError(f"BrowserCDPHelper only permits loopback hosts, got {host!r}")
        port_int = int(port)
        if not (1 <= port_int <= 65535):
            raise ValueError(f"Invalid CDP port: {port}")
        self.host = clean_host
        self.port = port_int
        self.timeout_s = float(timeout_s)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    @property
    def base_url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}"

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_s, connect=1.0),
                transport=self._transport,
            )
        return self._client

    async def list_tabs(self) -> list[TabInfo]:
        """Return open page tabs from loopback CDP `/json/list`, or `[]` if disabled."""
        if not self.enabled:
            return []
        try:
            resp = await self._http().get(f"{self.base_url}/json/list")
            if resp.status_code != 200:
                return []
            payload = resp.json()
        except Exception:
            return []
        if not isinstance(payload, list):
            return []
        tabs: list[TabInfo] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            tab_type = str(item.get("type") or "page")
            if tab_type != "page":
                continue
            tabs.append(
                TabInfo(
                    tab_id=str(item.get("id") or ""),
                    title=str(item.get("title") or ""),
                    url=str(item.get("url") or ""),
                    tab_type=tab_type,
                )
            )
        return tabs

    async def get_active_tab_url(self) -> str | None:
        """Return the URL of the first open page tab, or `None` if disabled/unavailable."""
        if not self.enabled:
            return None
        tabs = await self.list_tabs()
        for tab in tabs:
            if tab.url:
                return tab.url
        return None

    async def inspect_dom_summary(self, tab_id: str | None = None) -> DomSummary | None:
        """Return read-only tab metadata summary without executing JS or mutating page state."""
        if not self.enabled:
            return None
        try:
            resp = await self._http().get(f"{self.base_url}/json/list")
            if resp.status_code != 200:
                return None
            payload = resp.json()
        except Exception:
            return None
        if not isinstance(payload, list):
            return None
        target: dict[str, Any] | None = None
        for item in payload:
            if not isinstance(item, dict) or str(item.get("type") or "page") != "page":
                continue
            if tab_id is None or str(item.get("id") or "") == tab_id:
                target = item
                break
        if target is None:
            return None
        return DomSummary(
            tab_id=str(target.get("id") or ""),
            title=str(target.get("title") or ""),
            url=str(target.get("url") or ""),
            has_debugger_ws=bool(target.get("webSocketDebuggerUrl")),
        )

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
