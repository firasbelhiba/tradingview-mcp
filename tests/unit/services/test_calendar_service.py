"""Economic calendar, offline: the feed is faked."""
import time
from datetime import datetime, timezone

import pytest

from tradingview_mcp.core.services import calendar_service as cal

NOW = datetime(2026, 12, 23, 9, 0, tzinfo=timezone.utc).timestamp()
FEED = [
    {"title": "Core PCE Price Index m/m", "country": "USD", "date": "2026-12-23T08:30:00-05:00",
     "impact": "High", "forecast": "0.2%", "previous": "0.3%"},
    {"title": "Unemployment Claims", "country": "USD", "date": "2026-12-24T08:30:00-05:00",
     "impact": "Medium", "forecast": "", "previous": ""},
    {"title": "German Ifo", "country": "EUR", "date": "2026-12-23T04:00:00-05:00",
     "impact": "High", "forecast": "", "previous": ""},
    {"title": "Old news", "country": "USD", "date": "2026-12-21T08:30:00-05:00",
     "impact": "High", "forecast": "", "previous": ""},
    {"title": "bad date", "country": "USD", "date": "soon", "impact": "High"},
]


@pytest.fixture(autouse=True)
def _fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    cal._cache.update(at=0.0, events=None, errors=[], retry_at=0.0)
    calls = {"n": 0}

    def fake_get(url):
        calls["n"] += 1
        if "nextweek" in url:
            raise OSError("404")
        return FEED
    monkeypatch.setattr(cal, "_get", fake_get)
    yield calls
    cal._cache.update(at=0.0, events=None, errors=[], retry_at=0.0)


def test_high_impact_usd_by_default_in_utc(_fresh):
    out = cal.upcoming(72, now=NOW)
    assert [e["title"] for e in out["events"]] == ["Core PCE Price Index m/m"]
    e = out["next"]
    assert e["at_utc"] == "2026-12-23T13:30+00:00" and e["in_hours"] == 4.5
    assert "Core PCE" in out["warning"]
    both = cal.upcoming(72, "Medium", ["USD", "EUR"], now=NOW)
    assert [e["title"] for e in both["events"]] == ["German Ifo", "Core PCE Price Index m/m",
                                                     "Unemployment Claims"]
    assert "error" in cal.upcoming(72, "Huge", now=NOW)


def test_cached_for_an_hour_then_on_disk(_fresh):
    cal.upcoming(72, now=NOW)
    cal.upcoming(72, now=NOW + 600)
    assert _fresh["n"] == 2, "this week + next week, once"
    cal._cache.update(at=0.0, events=None, errors=[], retry_at=0.0)  # a restart
    cal.upcoming(72, now=NOW + 1200)
    assert _fresh["n"] == 2, "picked up from disk, not refetched"


def test_a_dead_feed_falls_back_then_errors(_fresh, monkeypatch):
    cal.upcoming(72, now=NOW)

    def dead(url):
        raise OSError("429")
    monkeypatch.setattr(cal, "_get", dead)
    stale = cal.upcoming(72, now=NOW + 2 * 3600)
    assert stale["stale"] is True and stale["events"]
    assert "error" in cal.upcoming(72, now=NOW + 2 * 86_400)
