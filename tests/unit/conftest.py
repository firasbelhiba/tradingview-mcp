"""Shared fixtures for unit tests."""
import pytest


@pytest.fixture(autouse=True)
def _no_live_calendar(monkeypatch):
    """The economic calendar feed rate-limits hard; unit tests never reach it.
    Tests that need events fake ``calendar_service._get`` or ``upcoming``."""
    from tradingview_mcp.core.services import calendar_service

    def offline(url):
        raise OSError("network disabled in unit tests")

    monkeypatch.setattr(calendar_service, "_get", offline)
    calendar_service._cache.update(at=0.0, events=None, errors=[], retry_at=0.0)
    yield
    calendar_service._cache.update(at=0.0, events=None, errors=[], retry_at=0.0)
