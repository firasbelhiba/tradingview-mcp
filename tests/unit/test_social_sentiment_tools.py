"""The two keyless sentiment tools as the MCP server exposes them. Offline."""
from __future__ import annotations

import asyncio

from tradingview_mcp.core.services import social_sentiment_service as svc


def test_both_tools_are_registered_read_only_and_answer(monkeypatch):
    from tradingview_mcp import sdk, server

    tools = {t.name: t for t in server.mcp._tool_manager.list_tools()}
    for name in ("social_sentiment", "crypto_headlines"):
        ann = tools[name].annotations
        assert sdk.field(ann, "readOnlyHint") is True
        assert sdk.field(ann, "openWorldHint") is True
        doc = tools[name].description
        assert "Twitter" in doc and "ESTIMATE" in doc and "contrarian" in doc
    monkeypatch.setattr(svc, "social_sentiment", lambda symbol: {"symbol": symbol})
    assert asyncio.run(tools["social_sentiment"].fn(symbol="eth")) == {"symbol": "eth"}

    def boom(*_a):
        raise RuntimeError("bad")
    monkeypatch.setattr(svc, "crypto_headlines", boom)
    out = asyncio.run(tools["crypto_headlines"].fn())
    assert out["error"]["code"] == "INTERNAL_ERROR"
