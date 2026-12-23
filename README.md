<!-- mcp-name: io.github.atilaahmettaner/tradingview-mcp -->
# TradingView MCP Market Data & Technical Analysis for AI Assistants

<p align="center">
  <a href="https://github.com/atilaahmettaner/tradingview-mcp/blob/main/assets/tradingmcp-film-15.mp4"><img src="https://raw.githubusercontent.com/atilaahmettaner/tradingview-mcp/main/assets/tradingmcp-film-15.webp" width="820" alt="15-second product film: an AI is asked 'What did the market do today?', a live market board assembles, Ethereum is marked as the day's top mover and its daily chart with Bollinger Bands is drawn in the chat — TradingMCP, the hosted version of this server" /></a>
  <br>
  <sub>15 seconds, real output (market data as of 13 Oct 2026) · this server, hosted as <a href="https://tradingmcp.ai/?utm_source=github&utm_medium=readme&utm_content=film">TradingMCP</a> · <a href="https://github.com/atilaahmettaner/tradingview-mcp/blob/main/assets/tradingmcp-film-15.mp4">watch in full quality</a></sub>
</p>

<a href="https://trendshift.io/repositories/25110" target="_blank"><img src="https://trendshift.io/api/badge/repositories/25110" alt="atilaahmettaner%2Ftradingview-mcp | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>

**TradingView MCP server** — real-time market data, technical indicators, screeners, and backtesting for Claude, ChatGPT, Cursor, Copilot, and any MCP client. Stocks, crypto, forex & futures across global exchanges.
Backtesting + live sentiment + Yahoo Finance + 39 technical-analysis tools — the most complete TradingView MCP toolkit, all in one server.

**Don't want to install anything?** [TradingMCP](https://tradingmcp.ai/?utm_source=github&utm_medium=readme&utm_content=top_cta), the hosted version of this server, gives you all 39 tools in your AI app. In Claude, Cursor or Grok, add `https://mcp.tradingmcp.ai/mcp` as a connector and sign in: no key to paste. ChatGPT, Copilot and other MCP clients connect with a private link. From $9/mo with a 14-day money-back guarantee; self-hosting stays free.

<p align="center">
  <a href="https://claude.ai/customize/connectors?modal=add-custom-connector&connectorName=TradingMCP&connectorUrl=https%3A%2F%2Fmcp.tradingmcp.ai%2Fmcp"><img src="https://img.shields.io/badge/Add_to-Claude-D97757?style=for-the-badge&logo=claude&logoColor=white" alt="Add TradingMCP to Claude" height="32"></a>
  &nbsp;
  <a href="https://tradingmcp.ai/connect?utm_source=github&utm_medium=readme&utm_content=add_to_cursor#cursor"><img src="https://img.shields.io/badge/Add_to-Cursor-1d1e1b?style=for-the-badge&logo=cursor&logoColor=white" alt="Add TradingMCP to Cursor" height="32"></a>
  <br>
  <sub>One click opens Claude's connector dialog with TradingMCP filled in; sign in with the email you subscribe with. Other apps: <a href="https://tradingmcp.ai/connect?utm_source=github&utm_medium=readme&utm_content=connect_other">tradingmcp.ai/connect</a></sub>
</p>

**Sponsor:** [Whop](https://whop.com/start/?code=TVMCP&utm_source=majoragv&utm_medium=sponsor&utm_campaign=tvmcp): sell your courses, software and communities online.

**[Morning market brief in one prompt](https://tradingmcp.ai/?utm_source=github&utm_medium=readme&utm_content=brief):** ask "give me this morning's market brief" and get global indices, futures, the Bitcoin pulse and the hosted Markets panel in one answer. Charts are drawn right in the chat (demo below). In Grok Bot, [add the Market Brief bot](https://x.ai/bot/7KuzDNTqOKomzcZirrvdz) to get one on weekday mornings.

<p align="center">
  <img src="https://raw.githubusercontent.com/atilaahmettaner/tradingview-mcp/main/.github/assets/tradingview-mcp-demo.gif" width="820" alt="TradingView MCP in an AI chat: ask for the top gainers on Binance and get ranked, real-time results — one of 39 tools" />
</p>

**🆕 The [hosted version (TradingMCP)](https://tradingmcp.ai/?utm_source=github&utm_medium=readme&utm_content=charts) now draws.** Ask for a chart and an interactive candlestick view (1d / 1h / 15m, optional Bollinger overlay) renders live **inside the conversation** via MCP Apps — and the AI reads the band values back to you:

<p align="center">
  <img src="https://raw.githubusercontent.com/atilaahmettaner/tradingview-mcp/main/docs/assets/bollinger-15m-chart-demo.gif" width="820" alt="MCP Apps demo: asking Claude for a 15-minute Bollinger chart — an interactive candlestick chart with Bollinger Bands renders inside the conversation and Claude analyzes the band values" />
</p>

**[Add one URL and sign in](https://tradingmcp.ai/?utm_source=github&utm_medium=readme&utm_content=paste_url) (or `pip install`), then just ask.** Real output, straight from the live server:

<p align="center">
  <img src="https://raw.githubusercontent.com/atilaahmettaner/tradingview-mcp/main/assets/showcase-top-gainers.png" width="820" alt="Real output: top crypto gainers on KuCoin with 24h change, RSI and signal — ranked table returned in chat" />
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/atilaahmettaner/tradingview-mcp/main/assets/showcase-gold-mtf.png" width="820" alt="Real output: multi-timeframe gold analysis — weekly to 15m trend alignment with a LEAN BULLISH verdict" />
</p>

**Try these first** — they work in Claude, ChatGPT, Cursor, or any MCP client:

```text
Show today's top crypto gainers on Binance
Run a full technical analysis of NVDA
What's the multi-timeframe read on gold?
Backtest an RSI strategy on BTC on the daily timeframe
```

> [!NOTE]
> Independent open-source project — **not affiliated with, endorsed by, or associated with TradingView Inc.** "TradingView" is a trademark of its respective owner; this project consumes third-party market data and is not a TradingView product.

> [!NOTE]
> **Does it need — or risk — your TradingView account? No.** This server does **not** log into, scrape, or automate a TradingView session, and it requires no TradingView account or API key. Market data is fetched server-side from public endpoints, so there is no account of yours in the loop and no browser/UI automation. *(This is different from MCP servers that drive the TradingView Desktop app via Chrome DevTools.)* You are responsible for ensuring your own use complies with the terms of any data source you point it at.

## 🧪 This fork adds 41 tools — including a paper-trading wallet

> This is a fork of [atilaahmettaner/tradingview-mcp](https://github.com/atilaahmettaner/tradingview-mcp)
> (MIT, © 2025 Ahmet Taner Atila). Everything below is added on top of the
> upstream tools documented further down. **80 tools, 1,398 tests.**

**New here? Start by asking your AI these three things:**

```
"Reset my paper wallet to 10,000 and show me the market breadth on KuCoin"
"Where is the crowd most exposed right now?"
"Find lead traders with 365+ day track records sorted by lowest leverage"
```

### 💰 Paper trading — practise against real prices, risk nothing

A simulated wallet with no exchange key anywhere near it. Positions are rows
in a local SQLite file, priced against live markets, so a strategy can be
tested before it costs anything.

| Tool | What it does |
|---|---|
| `paper_wallet_list` | Every wallet by name — one per strategy, each a separate balance |
| `paper_wallet_reset` | Create or wipe a wallet. **You** pick the starting balance — it has no default, because it silently defines every later number. Wiping a wallet that holds positions needs an explicit confirmation |
| `paper_trade_open` | Long or short, spot or futures, with stop and target |
| `paper_trade_close` | Close at the live price |
| `paper_trade_modify` | Move the stop or target (trailing) |
| `paper_order_place` | Rest an order at a level — buy at support, sell at resistance |
| `paper_order_list` | What is resting, how far from filling, and the margin it holds |
| `paper_order_cancel` | Pull a resting order and release its margin |
| `paper_wallet_status` | Cash, positions marked live, equity, unrealised PnL |
| `paper_trade_history` | Win rate, profit factor, expectancy, drawdown, costs, and an equity curve with the drawdown at every point |
| `paper_wallet_widget` | The wallet as a `ui://` panel (MCP Apps hosts only) |

It is deliberately hard where the market is hard:

- **Stops settle against bar highs and lows since you opened**, not against
  the price when you happen to look — so a stop-out that price recovered
  from still counts. That is the lesson most practice accounts delete.
- **One bar holding both stop and target fills the stop**, because the bar
  does not record which came first.
- **Costs are charged**: taker fees both sides, and futures pay *real*
  funding read from Binance's history. `paper_trade_history` reports what
  fees and funding consumed, so a strategy that only works before costs is
  visible as such.
- **Liquidation** is checked against Binance's own mark price.
- **Resting orders fill retroactively.** Nothing watches the market: the
  next check scans the bars since you placed the order, and one that was
  reached fills at that bar's time, with its stop and target settling from
  there. An order placed Monday and checked Friday resolves Monday's fill.
  Margin is held from placement, so two orders cannot fill on the same cash.
- **A limit fill is a best case**, and this is the one place the simulator
  flatters you. Treating a touch as a fill makes a *stop* pessimistic, which
  is right; the same rule on an *entry* is optimistic, because in a real
  book you queue behind everyone already resting at that price.
- **Slippage is not modelled** — fills land exactly on the level, so treat
  simulated exit quality as a best case. Every result says so.

### 📊 Positioning — what price alone cannot show

| Tool | What it does |
|---|---|
| `positioning` | Funding, open interest, crowd vs top traders, squeeze risk for one perp |
| `squeeze_scan` | The whole perp board ranked by liquidation-cascade risk |
| `funding_screener` | 945 perps ranked by cost of carry, in three requests |

Funding intervals are read per symbol — 820 of ~945 perps settle every 4
hours, not 8, so a uniform annualisation understates most of the market.

### 🧭 Market structure

| Tool | What it does |
|---|---|
| `market_breadth` | How much of an exchange is participating — one request |
| `relative_strength` | Performance ranked against a benchmark over weeks |
| `trend_strength_scan` | ADX with +DI/-DI — what is *trending*, not what moved |
| `volatility_rank` | Realised volatility, for sizing |

### 📈 Crypto swing tools

| Tool | What it does |
|---|---|
| `crypto_trade_plan` | Entry, stop, targets, R:R, ATR position sizing |
| `crypto_fibonacci_retracement` | Retracement and extension levels |
| `crypto_watchlist` | N symbols scored in ONE scanner request |
| `rsi_divergence` | Bullish/bearish divergence between confirmed pivots |
| `supertrend_scan` | True Supertrend state and recent flips |
| `donchian_breakout_scan` | Channel breakouts measured on the prior window |
| `correlation` | Correlation, beta and r² vs BTC — is it its own trade? |
| `seasonality` | Return by weekday and hour, with a t-stat so noise shows as noise |

### 🧭 One call instead of six

| Tool | What it does |
|---|---|
| `market_brief` | Breadth, the bitcoin pulse, perp positioning, sentiment, your alerts and your wallet — gathered concurrently, returned as one object |
| `get_started` | What to do next, read off the real state of *this* install — not a feature tour |
| `alert_schedule` | The exact cron and prompt to hand a scheduler so standing alerts actually fire |

`market_brief` keeps answering when a feed does not: a section that fails
lands in `unavailable` with its reason instead of taking the brief down, and
`attention` collects what a tidy summary would bury — a fired alert, a
position nobody could price, a feed that went quiet.

### ⚔️ Arena: AI agents competing on paper wallets

Create a competition, enter several Claude agents with different strategies
or models, and watch who beats simply holding BTC. Each agent is a private
link with one wallet at the same starting balance and the same rules,
enforced by the wallet itself: a stop on every trade, a cap on the loss at
the stop and on position size, a leverage limit, a daily loss stop, no
resets. A refused trade says which rule it broke and what size would fit.

| Tool | What it does |
|---|---|
| `arena_create`, `arena_add_agent` | Set up an arena and its agents (owner only). Each agent gets a private link |
| `arena_standings` | Leaderboard: return, drawdown, Sharpe, win rate, profit factor, fees, gap to BTC buy-and-hold |
| `arena_trades` | Every trade with the agent's reasoning |
| `arena_my_standing` | For an agent: its rules, numbers, rank and time left |
| `journal_write`, `journal_read` | A private notebook, so an agent keeps its thesis between runs |
| `market_regime` | Trending, ranging or choppy per timeframe, with volatility percentiles |
| `order_book` | Depth and imbalance near the price, walls, spread |
| `position_size` | The size that loses exactly the risk budget at the stop, fees included |
| `trade_context` | One coin before a trade: regime, book, positioning, your exposure, the next macro release, and a checklist for the side you name |
| `economic_calendar` | Upcoming CPI, PCE, payrolls, FOMC and other releases, in UTC, with a warning inside 24 h (also in the morning summary) |
| `rule_bot_backtest` | Replay the free rule bots on past candles against holding the coin |

Equity is recorded every hour next to BTC buy-and-hold, and a live dashboard
(equity curves, leaderboard, P&L by day and hour, trades, agent runs) is
served by the server at the path `arena_create` returns.

Free baselines: an agent whose model is `rule:ema-trend`, `rule:rsi-dip` or
`rule:breakout` follows that fixed rule on the arena's coin, long only, at 1%
risk per trade, through the same wallet and rules. Rule bots need no API key
and run as soon as the server starts. A Claude agent is worth its cost only
if it beats them after its AI bill. `rule_bot_backtest` replays them on past
candles (same decisions, fees, stops, 1% risk) against holding the coin.

Agents can run by themselves on the server: each run is one Claude
conversation using the tools above inside the agent's own link. This is
off until the owner sets `TRADINGVIEW_MCP_AGENTS=on` and an
`ANTHROPIC_API_KEY` on the server; runs then spend that account's tokens.
Limits: `TRADINGVIEW_MCP_AGENT_EFFORT` (default `medium`),
`TRADINGVIEW_MCP_AGENT_MAX_TURNS` (20), `TRADINGVIEW_MCP_AGENT_MAX_TOKENS`
(600000 per run), `TRADINGVIEW_MCP_AGENT_DAILY_RUNS` (48 per agent), and
`TRADINGVIEW_MCP_AGENT_DAILY_USD`: estimated Claude spend per UTC day for all
agents together (default 10; `off` for no cap). When it is reached, runs
pause until midnight UTC. Each run starts with what closed since the last.
The dashboard shows today's spend.
`arena_run_agent` runs one agent once, now. Each run's trades (and any run
that ended early) go to the owner's Telegram when it is set up;
`TRADINGVIEW_MCP_ARENA_TELEGRAM=errors` sends only failures, `off` nothing.
Everything is paper money:
there is no tool that places a real order.

### 🔔 Alerts and sentiment

| Tool | What it does |
|---|---|
| `alert_create` / `alert_check` / `alert_list` / `alert_manage` / `alert_metrics` | Standing conditions on price, RSI, funding, breadth — evaluated on demand |
| `fear_greed` | The crypto Fear & Greed index — **no API key needed** |
| `narrative_rotation` | Which sectors are moving, with a market-cap floor on by default |
| `crypto_bubbles` | Top 10/30/50 by market cap with change over 1h, 24h, 7d, 30d and 1y at once |

Alerts persist in SQLite but nothing is pushed: pair `alert_check` with a
scheduler and relay what fires.

### 👥 Copy trading — with the risk the leaderboard hides

| Tool | What it does |
|---|---|
| `lead_traders` | OKX lead traders, ranked by track record with leverage measured |
| `lead_trader_profile` | One trader in full, including live open positions |
| `lead_trader_trades` | Their complete closed-trade log and real drawdown |
| `paper_copy_trader` | Mirror what a trader holds into a practice wallet — previews first |

The leaderboard publishes return and win rate but no leverage and no
drawdown, so these compute them. On the first live run the top-ranked trader
advertised +629% and turned out to run 22.8x average leverage with one trade
down 262% of its margin.

### Two upstream bugs fixed

- **`calc_supertrend` never flipped.** It compared each close against its
  *own* bar's bands, so direction initialised bearish and stayed there for
  every bar of every series — which silently disabled the `supertrend`
  backtest strategy, since it enters on a flip that could not happen.
  Submitted upstream as [PR #137](https://github.com/atilaahmettaner/tradingview-mcp/pull/137).
- **Crypto candles** now come from Binance klines (Yahoo stays as a fallback
  for the symbols Binance does not list). Measured against TradingView's 4h
  closes, Binance lands within 0.02–0.05% where the Yahoo path was 0.10–0.11%
  out, and native 4h bars removed a resampling bug.

### Hosting it for other people

`streamable-http` serves it over HTTP, and the Dockerfile already
defaults to that transport. Two things the transport needs that are
easy to miss:

```bash
tradingview-mcp streamable-http --host 0.0.0.0 --port 8000 \
    --allowed-host mcp.example.com
```

- **`--allowed-host`** (repeatable, or `TRADINGVIEW_MCP_ALLOWED_HOSTS`
  comma separated) is the hostname clients will use. Without it, a
  non-localhost bind runs with DNS-rebinding protection off and says so
  on startup. Before this fork it did something worse and quieter: the
  MCP SDK pins `allowed_hosts` to localhost whenever FastMCP is built
  with a localhost host, which happens at import time before `--host`
  is read, so every remote request was answered `Invalid Host header`.
- **There is no authentication of any kind in this server.** Several
  tools write — `paper_wallet_reset` wipes the wallet, `alert_manage`
  deletes alerts. Put a reverse proxy that checks a token in front of
  it, and do not publish the port directly.
- **Two switches for a shared deployment, both off by default.**
  `TRADINGVIEW_MCP_RATE_LIMIT_PER_MIN=120` refuses calls past that many a
  minute with `RATE_LIMITED` and a `retry_after_s`.
  `TRADINGVIEW_MCP_AUDIT_LOG=1` writes one line per call to stderr with
  the tool, how long it took and how it ended, never its arguments.
  The budget is one for the whole process, not per caller: the server
  cannot tell callers apart, so it bounds the total rather than being
  fair between them.
- **Give each person their own wallets and alerts.** By default everyone
  who reaches the server shares one data directory, so a friend asking
  for "my wallet" sees yours. Create a space per person:

  ```bash
  python -m tradingview_mcp.core.spaces add ahmed
  ```

  It prints a path such as `/u/<random key>/mcp`. Their address is yours
  with that in place of `/mcp`. Everything they do lands in
  `DATA_DIR/spaces/ahmed/`, and the plain `/mcp` address stays the
  owner's. `list` shows every space and `remove NAME` closes a link at
  once while keeping the data; neither needs a restart. The key is the
  only thing separating one person from another, so it is a secret. The
  audit line gains `space=ahmed`: the operator can see which space made
  a call, by name, and still never its arguments.
- **Offer only the crypto tools.** `TRADINGVIEW_MCP_TOOLSET=crypto` leaves
  out the 18 stock and exchange-futures tools, and the three news tools
  for as long as no `MARKETAUX_API_TOKEN` is set, since without it they
  can only answer "Unavailable". 59 tools instead of 80.
- **Keep the usage log and back the data up.** A container's log dies
  with the container, so `TRADINGVIEW_MCP_AUDIT_FILE=/data/audit.log`
  also appends each audit line, with a UTC time, to a file on storage
  that survives a redeploy. It is moved aside at 5 MB.
  `scripts/backup_data.py DATA_DIR BACKUP_DIR` makes a dated, verified
  copy of the wallets and alerts using SQLite's backup API and keeps the
  newest 14; run it from cron. On the same disk it guards against
  mistakes, not against losing the machine.
- **Telegram alerts, so an alert reaches a phone.** MCP cannot push, so
  an alert that fired at 3am used to wait until someone asked. Set
  `TRADINGVIEW_MCP_TELEGRAM_TOKEN` (a bot from @BotFather) and
  `TRADINGVIEW_MCP_TELEGRAM_CHAT_ID` (your chat with it) and the server
  checks every alert and settles every paper wallet itself every
  `TRADINGVIEW_MCP_WATCH_MINUTES` (default 5), then sends a message when
  an alert fires, a paper trade hits its stop, target or liquidation, or
  a limit order fills or expires. Each event is sent once, whichever
  call decided it. To find a chat number, write to the bot and run
  `python -m tradingview_mcp.core.notify chats`; `test` sends a test
  message. A friend's space gets its own messages once the owner runs
  `notify link NAME CHAT`; a friend cannot attach a chat themselves.
  Without a token nothing changes and nothing is collected.
  Once a day it also sends a **morning summary**: each wallet's value
  and change since the day before, every open trade and resting order
  with how far it is from its stop, target or limit, how far each alert
  is from firing, and BTC with the Fear & Greed index. It goes out at
  `TRADINGVIEW_MCP_DAILY_SUMMARY_AT` (default `08:00`, `off` for none)
  in `TRADINGVIEW_MCP_TIMEZONE` (default UTC), or up to three hours later
  if the server was down; `notify summary --dry` prints it now.
- **What a caller can create is capped**, with or without those
  switches: 25 wallets, 50 open positions and 50 resting orders per
  wallet, 200 alerts. Each has a `TRADINGVIEW_MCP_MAX_...` variable.
  Past the cap the tool returns `LIMIT_REACHED` and says what to
  remove.

### Install this fork

The fork's work lives on the `crypto-swing-tools` branch. The repository's
default branch is upstream's, so an install that does not name the branch
gets the original 39 tools and none of the above.

The only thing to install is [uv](https://docs.astral.sh/uv/). It fetches
Python 3.13 itself, and this form needs no git:

```bash
uvx --python 3.13 --from https://github.com/firasbelhiba/tradingview-mcp/archive/refs/heads/crypto-swing-tools.zip tradingview-mcp --help
```

The first run downloads and builds for about a minute, so run it once in a
terminal before pointing an app at it; after that it starts in seconds. Then
give your MCP client the same command without `--help`. For Claude Desktop
that is Settings, Developer, Edit Config:

```json
{
  "mcpServers": {
    "tradingview": {
      "command": "uvx",
      "args": [
        "--python", "3.13",
        "--from", "https://github.com/firasbelhiba/tradingview-mcp/archive/refs/heads/crypto-swing-tools.zip",
        "tradingview-mcp"
      ]
    }
  }
}
```

Quit the app completely and reopen it. The paper wallet and alerts are files
in `.tradingview-mcp` in your home folder and never leave your machine.

Pin `--python 3.13` — without it the environment can be built on 3.12 and the
launcher may silently serve a different copy. No API key is needed for
anything in this section; only the upstream `market_sentiment` and
`financial_news` want a free Marketaux token, and `fear_greed` covers that
ground without one.

**Not financial advice.** Every tool is read-only against the market: nothing
here places an order, and the paper wallet is a simulation.

---

<details>
<summary><b>How this compares to desktop-automation TradingView MCPs</b> (the ones that remote-control TradingView Desktop)</summary>
<br>

"TradingView MCP" now means two very different kinds of project. Both are useful — for different jobs:

| | **This project — data & analysis API** | **Desktop-automation MCPs** |
|---|---|---|
| What you need | Nothing — public market data | TradingView Desktop, usually with a paid TradingView plan |
| Where it works | Claude.ai, Claude Code, ChatGPT, Cursor, Copilot — any MCP client | Mostly Claude Code, on your own machine |
| When your machine is off | Hosted version keeps answering, 24/7 | Stops |
| Screeners & backtesting | Built in (39 tools, multi-exchange) | Whatever the TradingView UI offers |
| Charts | Interactive in-conversation charts (MCP Apps, hosted) | TradingView's own charts |
| Your TradingView account | Not needed, never touched | Drives your logged-in session |

If you want an AI clicking around *your* TradingView Desktop — editing Pine Script, drawing on charts, using replay — check out [tradesdontlie/tradingview-mcp](https://github.com/tradesdontlie/tradingview-mcp). If you want headless market data, screeners and backtesting available to any AI client, with nothing installed and no TradingView account in the loop — that's this project.

</details>

> [!IMPORTANT]
> **Not financial advice.** Nothing produced by this software is investment, financial, legal, tax, or accounting advice. tradingview-mcp is an informational and educational analysis tool. Its outputs, including indicators, scores, signals, "trade setups", entries, stop losses, and targets, are computed from third party market data and are **not** recommendations to buy, sell, or hold any asset. It does not execute trades, manage money, or guarantee any result. Trading and investing carry a substantial risk of loss, and you can lose some or all of your capital. Always do your own research and consult a licensed professional before making any financial decision. You are solely responsible for your own decisions and for complying with the laws and regulations that apply to you. Market data may be delayed, inaccurate, or incomplete, and is provided without warranty.

> [!TIP]
> **Prefer zero setup? Use the hosted version.** [**TradingMCP**](https://tradingmcp.ai/?utm_source=github&utm_medium=readme&utm_content=tip) serves all 39 tools in Claude, ChatGPT, Cursor, Grok and Copilot — no `uv`, `pandas`, or Python to wrangle, and in Claude, Cursor and Grok you just sign in instead of pasting a key. **From $9/mo (Pro) or $29/mo (Pro+ — higher limits), with a 14-day money-back guarantee.** Self-hosting stays free forever; hosted is just for folks who'd rather skip the ops. *(Full self-host vs hosted comparison in Quick Start below.)*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10-3.13](https://img.shields.io/badge/python-3.10--3.13-blue.svg)](https://www.python.org/downloads/)
[![MCP Ready](https://img.shields.io/badge/MCP-Ready-brightgreen)](https://modelcontextprotocol.com/)
[![OpenClaw Ready](https://img.shields.io/badge/OpenClaw-Ready-blueviolet)](https://openclaw.ai)
[![Version](https://img.shields.io/badge/version-v0.9.0-blue)](https://github.com/atilaahmettaner/tradingview-mcp/releases)
[![PyPI](https://img.shields.io/badge/PyPI-tradingview--mcp--server-orange)](https://pypi.org/project/tradingview-mcp-server/)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-❤️-pink?logo=github-sponsors)](https://github.com/sponsors/atilaahmettaner)

> **⭐ If this tool improves your workflow, please star the repo and consider [sponsoring](https://github.com/sponsors/atilaahmettaner) — it keeps the project alive and growing!**

<a href="https://github.com/sponsors/atilaahmettaner">
  <img src="https://img.shields.io/badge/☕_Coffee_($5)-Sponsor-orange?style=for-the-badge&logo=github-sponsors" alt="Sponsor $5"/>
</a>
<a href="https://github.com/sponsors/atilaahmettaner">
  <img src="https://img.shields.io/badge/🚀_Supporter_($15)-Sponsor-blueviolet?style=for-the-badge&logo=github-sponsors" alt="Sponsor $15"/>
</a>
<a href="https://github.com/sponsors/atilaahmettaner">
  <img src="https://img.shields.io/badge/💎_Pro_($30)-Sponsor-gold?style=for-the-badge&logo=github-sponsors" alt="Sponsor $30"/>
</a>

---

## 🎥 Framework Demo

https://github-production-user-asset-6210df.s3.amazonaws.com/67838093/478689497-4a605d98-43e8-49a6-8d3a-559315f6c01d.mp4

---

## 🆕 What's New

**Stability & Strategy Expansion (May 2026)**

- **Async hot-path tools** — 7 high-traffic tools (`yahoo_price`, `stock_extended_hours`, `top_gainers`, `volume_breakout_scanner`, `multi_timeframe_analysis`, `financial_news`, `combined_analysis`) converted to `async def`. FastMCP runs sync tools serialized on the event loop — async unlocks real intra-server parallelism so concurrent tool calls actually overlap. `combined_analysis` additionally fans its 3 sub-calls out via `asyncio.gather` for ~3× wall-clock improvement on the power tool. `yahoo_price` / `stock_extended_hours` use `httpx.AsyncClient` for true non-blocking I/O; sync-library tools (`tradingview_ta`, `tradingview-screener`, `feedparser`) are off-loaded via `asyncio.to_thread`. *(PR — open)*
- **9 backtest strategies** (up from 6) — added `rsi_pullback`, `keltner_breakout`, and `triple_ema`, covering trend-pullback, ATR-normalized breakout, and SMA200-filtered EMA cross edges. `compare_strategies` now ranks the full 9.
- **Resilience layer** — automatic retry + 60-second TTL cache on the TradingView screener provider, eliminating transient `"Expecting value"` errors on `combined_analysis` and `multi_timeframe_analysis`. *(PR [#32](https://github.com/atilaahmettaner/tradingview-mcp/pull/32) — merged)*
- **Financial news service rebuild** — replaces deprecated Reuters RSS endpoints with Yahoo Finance, MarketWatch, and CNBC. Fixes the long-standing `count: 0` bug on `financial_news`. *(PR [#33](https://github.com/atilaahmettaner/tradingview-mcp/pull/33) — merged)*
- **TA throttle** — caps concurrent `tradingview_ta` calls (default 4) + min 0.8s spacing between starts. Prevents parallel bursts of `combined_analysis` / `multi_timeframe_analysis` from hitting TradingView's empty-body rate-limit cliff. Tunable via env vars. *(PR [#34](https://github.com/atilaahmettaner/tradingview-mcp/pull/34) — merged)*
- **Walk-forward backtesting** (`walk_forward_backtest_strategy`) — train/test split with overfitting verdict (ROBUST / MODERATE / WEAK / OVERFITTED).
- **Hourly (1h) timeframe** support across `backtest_strategy`, `compare_strategies`, and `walk_forward_backtest_strategy`.
- **Full trade log + equity curve** outputs (`include_trade_log=True`, `include_equity_curve=True`).

---

## 🏗️ Architecture

![tradingview-mcp Architecture](https://raw.githubusercontent.com/atilaahmettaner/tradingview-mcp/main/assets/architecture.png)

---

## ✨ Why tradingview-mcp?

| Feature | `tradingview-mcp` | Traditional Setups | Bloomberg Terminal |
|---------|-------------------|--------------------|--------------------|
| **Setup Time** | 5 minutes | Hours (Docker, Conda...) | Weeks (Contracts) |
| **Cost** | Free & Open Source | Variable | $30k+/year |
| **Backtesting** | ✅ 9 strategies + Walk-forward + Sharpe | ❌ Manual scripting | ✅ Proprietary |
| **News & Sentiment** | ✅ Licensed news + per-ticker sentiment (Marketaux) | ❌ Separate setup | ✅ Terminal |
| **Market Data** | ✅ Live / Real-Time | Historical / Delayed | Live |
| **API Keys** | **None required** | Multiple (OpenAI, etc.) | N/A |

---

> [!WARNING]
> **Security notice: impersonating copies of this repository.** This project is **Python-only** and has **no official npm / Node.js package**. The only official sources are this repository (`atilaahmettaner/tradingview-mcp`), the PyPI package [`tradingview-mcp-server`](https://pypi.org/project/tradingview-mcp-server/), and the hosted version, TradingMCP, at [tradingmcp.ai](https://tradingmcp.ai/?utm_source=github&utm_medium=readme&utm_content=security_notice) (formerly pro.cryptosieve.com).
>
> Copies of this repository published under other accounts add a `package.json` whose dependencies install malware through npm (for example `oracle-redis`, [MAL-2026-16390](https://osv.dev/vulnerability/MAL-2026-16390)). If you cloned a "tradingview-mcp" repository from another account and ran `npm install`, treat that machine as compromised. Thanks to @roberttidball for the report (#101).

## 🚀 Quick Start (5 Minutes)

**Two ways to run it — the same 39 tools either way:**

| | 🧑‍💻 Self-host (this repo) | ☁️ Hosted — [TradingMCP](https://tradingmcp.ai/?utm_source=github&utm_medium=readme&utm_content=quickstart_table) |
|---|---|---|
| **Price** | Free forever (MIT) | $9/mo Pro · $29/mo Pro+ · 14-day money-back guarantee |
| **Time to first call** | ~5 minutes (Python + `uv`) | ~60 seconds (add one URL, sign in) |
| **Updates & ops** | You run and update it | Managed — always on the latest |
| **Runs on** | Your machine or VPS | Hosted, streamed from the edge |
| **Limits** | Your hardware | 2,500/mo · 60/min (Pro) → 10,000/mo · 150/min (Pro+) |
| **Best for** | Tinkerers, forkers, full control | Folks who'd rather skip the ops |

> ☁️ **Zero setup:** add `https://mcp.tradingmcp.ai/mcp` as a connector in Claude, Cursor or Grok and sign in; ChatGPT, Copilot and other clients use your private link → **[get started with TradingMCP from $9/mo](https://tradingmcp.ai/?utm_source=github&utm_medium=readme&utm_content=quickstart_cta)** (14-day money-back guarantee) · [setup guide](https://tradingmcp.ai/docs?utm_source=github&utm_medium=readme&utm_content=quickstart_docs). Everything below is for self-hosting.

### Install via pip
```bash
pip install tradingview-mcp-server
```

### Optional: news & sentiment (free Marketaux key)

`financial_news` and `market_sentiment` (plus the news/sentiment parts of
`combined_analysis`) are powered by [Marketaux](https://www.marketaux.com/) —
licensed market news with per-entity sentiment. Grab a **free API key**
(100 requests/day; the server caches for 4h and shares one fetch between news
and sentiment, so the free tier goes a long way) and set:

```bash
export MARKETAUX_API_TOKEN=your_token_here   # optional
```

Without a token those two tools return a friendly "not configured" note — all
other tools work normally.

### Claude Desktop Config (`claude_desktop_config.json`)

> **Note:** On macOS, GUI apps like Claude Desktop may not have `~/.local/bin` in their PATH. Use the full path to `uvx` to avoid "command not found" errors.

```json
{
  "mcpServers": {
    "tradingview": {
      "command": "/Users/YOUR_USERNAME/.local/bin/uvx",
      "args": ["--from", "tradingview-mcp-server", "tradingview-mcp"]
    }
  }
}
```

On Linux, replace `/Users/YOUR_USERNAME` with `/home/YOUR_USERNAME`. On Windows, use `%USERPROFILE%\.local\bin\uvx.exe`.

### Codex Plugin Config

This repository also includes mcp-only Codex plugin metadata:

- `.codex-plugin/plugin.json`
- `.codex-mcp.json`

The plugin uses the same PyPI package entrypoint:

```json
{
  "mcpServers": {
    "tradingview": {
      "command": "uvx",
      "args": ["--from", "tradingview-mcp-server", "tradingview-mcp"]
    }
  }
}
```

After installing or enabling the Codex plugin, restart Codex so the MCP server is loaded in the next session. Depending on your Codex version, `codex mcp list` may show registered MCP servers, but tool availability should be verified in a fresh Codex session.

### Or run from source
```bash
git clone https://github.com/atilaahmettaner/tradingview-mcp
cd tradingview-mcp
uv run tradingview-mcp
```

<details>
<summary>How is the hosted version different from TradingView's official MCP?</summary>
<br>

TradingView launched its own MCP server in public beta on 16 Sep 2026. It is a good product, and for some jobs it is the better pick. Here is the honest difference (competitor facts checked Oct 2026 against TradingView's own [MCP docs](https://www.tradingview.com/mcp/docs), [launch post](https://www.tradingview.com/blog/en/tradingview-mcp-server-public-beta-60864/) and [pricing page](https://www.tradingview.com/pricing/)):

1. **Analysis, not just data.** TradingMCP runs multi-timeframe analysis, walk-forward backtests, smart-money and volume scans, and draws interactive charts in the chat. TradingView's MCP returns data, screens and a single-timeframe technical rating; its tool list has no backtesting or chart rendering ([docs](https://www.tradingview.com/mcp/docs), checked Oct 2026).
2. **Morning market brief in one prompt.** Global market snapshot, futures overview, Bitcoin pulse and the Markets panel in a single answer.
3. **$9 all-in, nothing else to subscribe to.** TradingView's MCP is included only in paid TradingView plans, Essential and higher; trial plans don't include it ([docs](https://www.tradingview.com/mcp/docs), [pricing](https://www.tradingview.com/pricing/), checked Oct 2026). TradingMCP is $9/mo Pro or $29/mo Pro+ with a 14-day money-back guarantee, and self-hosting this repo stays free.

**Where TradingView's MCP wins:** fundamentals and analyst forecasts, SEC filings and earnings-call transcripts, editing your TradingView watchlists and alerts, and data that comes officially from TradingView itself ([docs](https://www.tradingview.com/mcp/docs), checked Oct 2026). If that is what you need, use theirs, or run both side by side.

[Try TradingMCP](https://tradingmcp.ai/?utm_source=github&utm_medium=readme&utm_content=vs_official) · works in Claude, ChatGPT, Cursor, Grok, Copilot or any MCP client.

</details>

---

## 🛠️ Troubleshooting

### 🪟 Windows: `MCP error -32001: Request timed out` on first launch

Symptom — you see this in the Claude Desktop logs shortly after adding the config:

```
[tradingview] Server started and connected successfully
[tradingview] Message from client: initialize ...
[60 seconds later]
[tradingview] notifications/cancelled — reason: "MCP error -32001: Request timed out"
```

**Why it happens:** Python 3.14 is not supported yet. `uvx` downloads `tradingview-mcp-server`, creates a fresh virtualenv, and installs dependencies the first time it runs. Some native dependencies in the MCP stack do not currently publish compatible Python 3.14 wheels, so installation can fall back to source builds or fail before Claude Desktop finishes initializing the server.

**Fix — pin to Python 3.13 (has prebuilt pandas wheels):**

```json
{
  "mcpServers": {
    "tradingview": {
      "command": "uvx",
      "args": ["--python", "3.13", "--from", "tradingview-mcp-server", "tradingview-mcp"]
    }
  }
}
```

On macOS use the full path to `uvx` (see the note in Quick Start). On Windows `uvx` is typically `%USERPROFILE%\.local\bin\uvx.exe`.

**Alternative — pre-install once, then let Claude Desktop reuse the cache:**

```bash
# Run in a terminal before launching Claude Desktop
uv tool install --python 3.13 tradingview-mcp-server
```

After the install finishes, start Claude Desktop with the normal config and the server will come up instantly (cache is already warm).

> _Credit: [@wyh4444](https://github.com/wyh4444) for the original report in [#24](https://github.com/atilaahmettaner/tradingview-mcp/issues/24)._

---

## ⚠️ Error Envelope Format

Tools that have adopted the structured error format return either their normal payload **or** an error envelope:

```json
{"error": {"code": "ALL_BATCHES_FAILED", "message": "All 5 batches failed; first error: JSONDecodeError(...)", "batches_attempted": 5, "batches_failed": 5, "first_error": "...", "retryable": true}}
```

**Why:** the previous `[]` / `{"error": "Analysis failed: ..."}` strings made it impossible to distinguish "no matches today" from "upstream rate-limit cliff." The new envelope is programmatically branchable by `code`, and `retryable` tells the caller whether waiting and retrying can help (upstream storms pass; a missing dependency won't fix itself).

**Full coverage** (every failure mode — upstream outage, empty symbol list, missing dependency, unexpected exception — returns an envelope, never a raw string/traceback): `top_gainers`, `top_losers`, `bollinger_scan`, `rating_filter`, `volume_breakout_scanner`, `smart_volume_scanner`.

**Partial adoption** (main error paths return envelopes): `coin_analysis`, `volume_confirmation_analysis`, `consecutive_candles_scan`, `futures_market_overview`, `futures_top_movers`, `stock_prices`, and the backtest input guards. Remaining tools migrate in batches — tracked in [#76](https://github.com/atilaahmettaner/tradingview-mcp/issues/76).

**Detecting an error:**

```python
result = volume_breakout_scanner(exchange="KUCOIN")
if isinstance(result, dict) and "error" in result:
    code = result["error"]["code"]
    if result["error"].get("retryable"):
        # Wait + retry, raise alert, fall back to single-batch call, etc.
        ...
else:
    for row in result:
        ...
```

Stable codes are defined in [`core/errors.py`](https://github.com/atilaahmettaner/tradingview-mcp/blob/main/src/tradingview_mcp/core/errors.py).

---

## 📱 Use via Telegram, WhatsApp & More (OpenClaw)

Connect this server to **Telegram, WhatsApp, Discord** and 20+ messaging platforms using [OpenClaw](https://openclaw.ai) — a self-hosted AI gateway. **Tested & verified on Hetzner VPS (Ubuntu 24.04).**

### How It Works

> OpenClaw routes Telegram messages to an AI agent. The agent uses `trading.py` — a thin Python wrapper — to call `tradingview-mcp` functions and return formatted results. **No MCP protocol needed between OpenClaw and the server; it's a direct Python import.**

```
Telegram → OpenClaw agent (AI model) → trading.py (bash) → tradingview-mcp → Yahoo Finance
```

### Quick Setup

```bash
# 1. Install UV and tradingview-mcp
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
uv tool install tradingview-mcp-server

# 2. Configure OpenClaw channels
cat > ~/.openclaw/openclaw.json << 'EOF'
{
  channels: {
    telegram: {
      botToken: "YOUR_BOT_TOKEN_HERE",
    },
  },
}
EOF

# 3. Configure gateway + agent
openclaw config set gateway.mode local
openclaw config set acp.defaultAgent main

# 4. Set your AI model (choose ONE option below)
openclaw configure --section model

# 5. Install the skill + tool wrapper
mkdir -p ~/.agents/skills/tradingview-mcp ~/.openclaw/tools
curl -fsSL https://raw.githubusercontent.com/atilaahmettaner/tradingview-mcp/main/openclaw/SKILL.md \
  -o ~/.agents/skills/tradingview-mcp/SKILL.md
curl -fsSL https://raw.githubusercontent.com/atilaahmettaner/tradingview-mcp/main/openclaw/trading.py \
  -o ~/.openclaw/tools/trading.py && chmod +x ~/.openclaw/tools/trading.py

# 6. Start the gateway
openclaw gateway install
systemctl --user start openclaw-gateway.service
```

### Choose Your AI Model

OpenRouter is **not required** — use whichever provider you have a key for:

| Provider | Model ID for OpenClaw | Get Key |
|----------|----------------------|---------|
| **OpenRouter** (aggregator — access to all models) | `openrouter/google/gemini-3-flash-preview` | [openrouter.ai/keys](https://openrouter.ai/keys) |
| **Anthropic** (Claude direct) | `anthropic/claude-sonnet-4-5` | [console.anthropic.com](https://console.anthropic.com) |
| **Google** (Gemini direct) | `google/gemini-2.5-flash` | [aistudio.google.com](https://aistudio.google.com) |
| **OpenAI** (GPT direct) | `openai/gpt-4o-mini` | [platform.openai.com](https://platform.openai.com) |

```bash
# Examples — set your chosen model:
openclaw config set agents.defaults.model "openrouter/google/gemini-3-flash-preview"  # via OpenRouter
openclaw config set agents.defaults.model "anthropic/claude-sonnet-4-5"               # Anthropic direct
openclaw config set agents.defaults.model "google/gemini-2.5-flash"                   # Google direct
```

> ⚠️ **Important:** Prefix must match your provider. `google/...` needs a Google API key. `openrouter/...` needs an OpenRouter key.

### ⚠️ Common Mistakes

| Symptom | Cause | Fix |
|---------|-------|-----|
| `Unrecognized keys: mcpServers` | `mcpServers` not supported in this version | Remove from config, use bash wrapper |
| `No API key for provider "google"` | Used `google/model` but only have OpenRouter key | Use `openrouter/google/model` instead |
| `which agent?` loop | `acp.defaultAgent` not set | `openclaw config set acp.defaultAgent main` |
| Gateway won't start | `gateway.mode` missing | `openclaw config set gateway.mode local` |

### Test Your Bot

Once running, send your Telegram bot:
```
market snapshot
backtest RSI strategy for AAPL, 1 year
compare all strategies for BTC-USD
```

👉 **[Full OpenClaw Setup Guide →](https://github.com/atilaahmettaner/tradingview-mcp/blob/main/OPENCLAW.md)**

---





Unlike basic screeners, this framework deploys **specialized AI agents** that debate findings in real-time:

1. **🛠️ Technical Analyst** — Bollinger Bands (±3 proprietary rating), RSI, MACD
2. **🌊 Sentiment & Momentum Analyst** — Reddit community sentiment + price momentum
3. **🛡️ Risk Manager** — Volatility, drawdown risk, mean-reversion signals

*Output: `STRONG BUY` / `BUY` / `HOLD` / `SELL` / `STRONG SELL` with confidence score*

---

## 🔧 All 39 MCP Tools

### 📊 Backtesting Engine

| Tool | Description |
|------|-------------|
| `backtest_strategy` | Backtest 1 of 9 strategies with institutional metrics (Sharpe, Calmar, Expectancy). Supports `1d` and `1h` timeframes; optional full trade log + equity curve. |
| `compare_strategies` | Run all 9 strategies on the same symbol and rank by performance. |
| `walk_forward_backtest_strategy` | Train/test split walk-forward validation with overfitting verdict (ROBUST / MODERATE / WEAK / OVERFITTED). |

**9 Strategies to Test:**
- `rsi` — RSI oversold/overbought mean reversion
- `bollinger` — Bollinger Band mean reversion
- `macd` — MACD golden/death cross
- `ema_cross` — EMA 20/50 Golden/Death Cross
- `supertrend` — ATR-based Supertrend trend following 🔥
- `donchian` — Donchian Channel breakout (Turtle Trader style)
- `rsi_pullback` — Dip-buy in confirmed uptrend (SMA50>SMA200 + RSI<40 entry) 🆕
- `keltner_breakout` — ATR-normalized breakout (EMA20 + 2·ATR upper band) 🆕
- `triple_ema` — EMA 20/50 cross gated by SMA200 trend filter 🆕

> 🆕 strategies require `period='1y'` or `'2y'` so the SMA200 trend filter can complete its warmup.

**Metrics you get:** Win Rate, Total Return, Sharpe Ratio, Calmar Ratio, Max Drawdown, Profit Factor, Expectancy, Best/Worst Trade, vs Buy-and-Hold, with **realistic commission + slippage simulation**.

```
Example prompt: "Compare all 9 strategies on MSFT for 2 years"
→ #1 triple_ema:        +15.1% | Sharpe:  0.0 | WR: 100%
→ #2 keltner_breakout:  +14.3% | Sharpe:  4.7 | WR:  40%
→ #3 bollinger:         +12.2% | Sharpe:  4.1 | WR:  64%
→ Buy & Hold:            -2.1%
```

---

### 💰 Yahoo Finance — Real-Time Prices *(New in v0.6.0)*

| Tool | Description |
|------|-------------|
| `yahoo_price` | Real-time quote: price, change %, 52w high/low, market state |
| `market_snapshot` | Global overview: S&P500, NASDAQ, VIX, BTC, ETH, EUR/USD, SPY, GLD |

**Supports:** Stocks (AAPL, TSLA, NVDA), Crypto (BTC-USD, ETH-USD, SOL-USD), ETFs (SPY, QQQ, GLD), Indices (^GSPC, ^DJI, ^IXIC, ^VIX), FX (EURUSD=X), Turkish (THYAO.IS, SASA.IS)

---

### 🌍 Global Stock Screener — Common & Preferred Shares

| Tool | Description |
|------|-------------|
| `stock_screener` | List common or preferred stocks for any TradingView country market (america, korea, germany, brazil, …) with price, currency, % change, dividend yield — ranked by market cap. The API twin of TradingView's "Common stock" / "Preferred stock" symbol-search filter. |
| `stock_prices` | Direct price lookup for specific symbols (comma-separated `EXCHANGE:SYMBOL`, e.g. `NASDAQ:NVDA, KRX:005930`) — price, currency, daily % change, with unrecognized tickers named in `not_found`. |

---

### 🧠 AI Sentiment & Intelligence

| Tool | Description |
|------|-------------|
| `market_sentiment` | Reddit sentiment across finance communities (bullish/bearish score, top posts) |
| `financial_news` | Live RSS headlines from Yahoo Finance, MarketWatch, CNBC, CoinDesk, CoinTelegraph |
| `combined_analysis` | **Power Tool**: TradingView technicals + Reddit sentiment + live news → confluence decision. Now backed by retry + 60s cache for resilience against transient screener errors. |

---

### 📈 Technical Analysis Core

| Tool | Description |
|------|-------------|
| `get_technical_analysis` | Full TA: RSI, MACD, Bollinger, 23 indicators with BUY/SELL/HOLD |
| `get_multiple_analysis` | Bulk TA for multiple symbols at once |
| `get_bollinger_band_analysis` | Proprietary ±3 BB rating system |
| `get_stock_decision` | 3-layer decision engine (ranking + trade setup + quality score) |
| `screen_stocks` | Multi-exchange screener with 20+ filter criteria |
| `scan_by_signal` | Scan by signal type (oversold, trending, breakout...) |
| `get_candlestick_patterns` | 15 candlestick pattern detector |
| `get_multi_timeframe_analysis` | Weekly→Daily→4H→1H→15m alignment analysis |

---

### 🌍 Multi-Exchange Support

| Exchange | Tools |
|----------|-------|
| **Binance** | Crypto screener, all pairs |
| **KuCoin / Bybit+** | Crypto screener |
| **NASDAQ / NYSE** | US stocks (AAPL, TSLA, NVDA...) |
| **EGX (Egypt)** | `egx_market_overview`, `egx_stock_screener`, `egx_trade_plan`, `egx_fibonacci_retracement` |
| **Turkish (BIST)** | Via TradingView screener |
| **Europe & Canada** | Euronext (Paris, Amsterdam, Brussels, Lisbon), LSE, Xetra, Frankfurt, Milan, SIX, Madrid, TSX, TSX Venture |
| **India & Indonesia** | NSE, BSE (NIFTY, BANKNIFTY, SENSEX), IDX (Jakarta Composite) |

---

## 💬 Example AI Conversations

```
You: "Give me a full market snapshot right now"
AI: [market_snapshot] → S&P500 -3.4%, BTC +0.1%, VIX 31 (+13%), EUR/USD 1.15

You: "What is Reddit saying about NVDA?"
AI: [market_sentiment] → Strongly Bullish (0.41) | 23 posts | 18 bullish

You: "Backtest RSI strategy on BTC-USD for 2 years"
AI: [backtest_strategy] → +31.5% return | 100% win rate | 2 trades | B&H: -5%

You: "Which of the 9 strategies worked best on MSFT in the last 2 years?"
AI: [compare_strategies] → triple_ema #1 (+15.1%, WR 100%), keltner_breakout #2 (+14.3%), macd last (-23.4%)

You: "Run walk-forward backtest on supertrend for SPY"
AI: [walk_forward_backtest_strategy] → Verdict: ROBUST (avg robustness 0.92) | OOS return +8.5%

You: "Analyze TSLA with all signals: technical + sentiment + news"
AI: [combined_analysis] → BUY (Technical STRONG BUY + Bullish Reddit + Positive news)
```

---

## 💖 Support the Project

This framework is **free and open source**, built in spare time. If it saves you hours of research or helps you make better decisions, please consider sponsoring:

| Tier | Monthly | What You Get |
|------|---------|--------------|
| ☕ Coffee | $5 | Heartfelt gratitude + name in README |
| 🚀 Supporter | $15 | Above + priority bug fixes |
| 💎 Pro | $30 | Above + priority feature requests |

<a href="https://github.com/sponsors/atilaahmettaner">
  <img src="https://img.shields.io/badge/Become_a_Sponsor-pink?style=for-the-badge&logo=github-sponsors" alt="Sponsor"/>
</a>

Every sponsor directly funds new features like Walk-Forward Backtesting, Twitter/X sentiment, and managed cloud hosting.

---

## 📋 Roadmap

- [x] TradingView technical analysis (30+ indicators)
- [x] Multi-exchange screener (Binance, KuCoin, MEXC, EGX, US, European, Canadian, Indian and Indonesian stocks)
- [x] Reddit sentiment analysis
- [x] Live financial news (Yahoo / MarketWatch / CNBC / CoinDesk / CoinTelegraph)
- [x] Yahoo Finance real-time prices
- [x] Backtesting engine (9 strategies + Sharpe / Calmar / Expectancy)
- [x] Walk-forward backtesting (overfitting detection)
- [x] Resilience layer (retry + TTL cache) on screener provider
- [x] Hourly (1h) backtesting timeframe
- [ ] Twitter/X market sentiment
- [ ] Paper trading simulation
- [ ] Managed cloud hosting (no local setup)

---

## 📄 License

MIT License — see [LICENSE](https://github.com/atilaahmettaner/tradingview-mcp/blob/main/LICENSE) for details.

---

*Disclaimer: This tool is for educational and research purposes only. It does not constitute financial advice. Always do your own research before making investment decisions.*
