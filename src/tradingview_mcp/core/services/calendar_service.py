"""
Economic calendar: scheduled macro releases that move crypto.

US CPI, PCE, payrolls and FOMC decisions regularly move BTC by several
percent within minutes, and stops placed tight just before them get run.
This reads the free weekly calendar published by Forex Factory's feed
(this week's file; next week's appears late in the week), keeps it for an
hour, and falls back to the last good copy for a day if the feed is down.

Times come with a UTC offset and are returned in UTC.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from tradingview_mcp.core.errors import ErrorCode, make_error

_FEEDS = (
    "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
    "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
)
_FRESH_S = 3600.0
_STALE_OK_S = 86_400.0
_IMPACT_RANK = {"Holiday": -1, "Low": 0, "Medium": 1, "High": 2}

_lock = threading.Lock()
_cache: Dict[str, Any] = {"at": 0.0, "events": None, "errors": [], "retry_at": 0.0}
_BACKOFF_S = 300.0


def _get(url: str) -> Optional[list]:
    req = urllib.request.Request(url, headers={"User-Agent": "tradingview-mcp calendar"})
    with urllib.request.urlopen(req, timeout=15) as r:  # noqa: S310 - fixed https URL
        data = json.loads(r.read().decode("utf-8"))
    return data if isinstance(data, list) else None


def _parse(raw: list) -> List[Dict[str, Any]]:
    out = []
    for e in raw:
        try:
            when = datetime.fromisoformat(str(e["date"])).astimezone(timezone.utc)
        except (KeyError, ValueError, TypeError):
            continue
        out.append({
            "title": str(e.get("title") or "").strip(),
            "country": str(e.get("country") or "").upper(),
            "impact": str(e.get("impact") or ""),
            "at": when,
            "forecast": e.get("forecast") or None,
            "previous": e.get("previous") or None,
        })
    return out


def _disk_path():
    from tradingview_mcp.core import spaces

    return spaces.data_dir() / "economic_calendar.json"


def _load_disk() -> None:
    """Pick up the last good copy, so a restart does not refetch within the
    hour (the feed rate-limits hard)."""
    try:
        raw = json.loads(_disk_path().read_text(encoding="utf-8"))
        _cache.update(at=float(raw["at"]), events=_parse(raw["raw"]), errors=[])
    except Exception:  # noqa: BLE001 - no copy yet, or unreadable
        pass


def _save_disk(raw: list, at: float) -> None:
    try:
        path = _disk_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"at": at, "raw": raw}), encoding="utf-8")
        tmp.replace(path)
    except Exception:  # noqa: BLE001 - the memory copy still works
        pass


def events(now: Optional[float] = None) -> Dict[str, Any]:
    """Every event in the feeds that answered, cached for an hour."""
    now = now if now is not None else time.time()
    with _lock:
        if _cache["events"] is None:
            _load_disk()
        if _cache["events"] is not None and now - _cache["at"] < _FRESH_S:
            return {"events": _cache["events"], "stale": False, "errors": _cache["errors"]}
        if now < _cache.get("retry_at", 0.0):
            # The feed failed a moment ago: do not hammer it (it rate-limits).
            if _cache["events"] is not None and now - _cache["at"] < _STALE_OK_S:
                return {"events": _cache["events"], "stale": True, "errors": _cache["errors"]}
            return {"events": None, "stale": False,
                    "errors": _cache["errors"] or ["feed failed recently; retrying shortly"]}
        got: List[Dict[str, Any]] = []
        raws: list = []
        errors: List[str] = []
        for i, url in enumerate(_FEEDS):
            try:
                raw = _get(url)
                if raw:
                    raws.extend(raw)
                    got.extend(_parse(raw))
            except Exception as exc:  # noqa: BLE001 - next week's file is often absent
                if i == 0:
                    errors.append(f"{type(exc).__name__}: {str(exc)[:120]}")
        if got:
            seen, unique = set(), []
            for e in sorted(got, key=lambda x: x["at"]):
                key = (e["title"], e["country"], e["at"])
                if key not in seen:
                    seen.add(key)
                    unique.append(e)
            _cache.update(at=now, events=unique, errors=errors)
            _save_disk(raws, now)
            return {"events": unique, "stale": False, "errors": errors}
        _cache["retry_at"] = now + _BACKOFF_S
        _cache["errors"] = errors or ["no data"]
        if _cache["events"] is not None and now - _cache["at"] < _STALE_OK_S:
            return {"events": _cache["events"], "stale": True, "errors": errors}
        return {"events": None, "stale": False, "errors": errors or ["no data"]}


def _row(e: Dict[str, Any], now_dt: datetime) -> Dict[str, Any]:
    hours = (e["at"] - now_dt).total_seconds() / 3600
    return {"title": e["title"], "country": e["country"], "impact": e["impact"],
            "at_utc": e["at"].isoformat(timespec="minutes"),
            "in_hours": round(hours, 1),
            "forecast": e["forecast"], "previous": e["previous"]}


def upcoming(hours: float = 72, min_impact: str = "High",
             countries: Optional[List[str]] = None,
             now: Optional[float] = None) -> Dict[str, Any]:
    """Events from two hours ago to ``hours`` ahead, at or above ``min_impact``."""
    min_impact = (min_impact or "High").capitalize()
    if min_impact not in _IMPACT_RANK:
        return make_error(ErrorCode.INVALID_PARAMETER, "min_impact is Low, Medium or High.")
    wanted = {c.strip().upper() for c in (countries or ["USD"]) if c and c.strip()}
    got = events(now)
    if got["events"] is None:
        return make_error(ErrorCode.UPSTREAM_ERROR,
                          "Economic calendar unavailable: " + "; ".join(got["errors"]),
                          retryable=True)
    now_dt = datetime.fromtimestamp(now if now is not None else time.time(), timezone.utc)
    lo, hi = -2.0, float(hours)
    rows = []
    for e in got["events"]:
        if "ALL" not in wanted and e["country"] not in wanted:
            continue
        if _IMPACT_RANK.get(e["impact"], 0) < _IMPACT_RANK[min_impact]:
            continue
        r = _row(e, now_dt)
        if lo <= r["in_hours"] <= hi:
            rows.append(r)
    covered_to = (max(e["at"] for e in got["events"]).isoformat(timespec="minutes")
                  if got["events"] else None)
    nxt = next((r for r in rows if r["in_hours"] >= 0), None)
    return {
        "events": rows,
        "next": nxt,
        "warning": (f"{nxt['title']} ({nxt['country']}) in {nxt['in_hours']} h: "
                    "expect a fast move; tight stops get run around releases"
                    if nxt and nxt["in_hours"] <= 24 and nxt["impact"] == "High" else None),
        "covers_until_utc": covered_to,
        "stale": got["stale"] or None,
        "source": "Forex Factory weekly calendar feed (this week; next week once published)",
        "as_of": now_dt.isoformat(timespec="seconds"),
    }
