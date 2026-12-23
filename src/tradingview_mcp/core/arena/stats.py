"""
Leaderboard numbers from an agent's recorded equity and its closed trades.

Pure functions over plain lists, so every number here can be checked by
hand. Each says what it is and when it is too thin to mean much: a Sharpe
ratio from three days of hourly points is mostly noise, and a 100% win rate
over two trades is two trades. head_to_head alone reads the arena store, to
put those functions together for a whole arena.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HOURS_PER_YEAR = 24 * 365


def total_return_pct(start: float, end: float) -> Optional[float]:
    if not start:
        return None
    return (end - start) / start * 100


def max_drawdown_pct(values: Sequence[float]) -> float:
    """Largest fall from a running peak, as a positive percentage."""
    peak = None
    worst = 0.0
    for v in values:
        if peak is None or v > peak:
            peak = v
        if peak and peak > 0:
            worst = max(worst, (peak - v) / peak * 100)
    return worst


def hourly_returns(values: Sequence[float]) -> List[float]:
    return [
        (b - a) / a for a, b in zip(values, values[1:]) if a
    ]


def sharpe(values: Sequence[float]) -> Optional[float]:
    """Annualised Sharpe from hourly equity, risk-free 0. None under 48 points."""
    returns = hourly_returns(values)
    if len(returns) < 48:
        return None
    mean = sum(returns) / len(returns)
    var = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    std = math.sqrt(var)
    if std == 0:
        return None
    return mean / std * math.sqrt(HOURS_PER_YEAR)


def trade_stats(closed: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Win rate, profit factor, average win/loss, fees, from closed positions."""
    pnls: List[float] = []
    fees = 0.0
    for p in closed:
        pnls.append(float(p.get("realised_pnl") or 0.0))
        fees += float(p.get("entry_fee") or 0.0) + float(p.get("exit_fee") or 0.0)
    wins = [x for x in pnls if x > 0]
    losses = [x for x in pnls if x <= 0]
    gross_win = sum(wins)
    gross_loss = -sum(losses)
    return {
        "trades": len(pnls),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(len(wins) / len(pnls) * 100, 1) if pnls else None,
        # None when nothing has lost yet: a ratio over zero losses is not a
        # number, and "infinite" after two winning trades says nothing.
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else None,
        "avg_win": round(gross_win / len(wins), 2) if wins else None,
        "avg_loss": round(-gross_loss / len(losses), 2) if losses else None,
        "best": round(max(pnls), 2) if pnls else None,
        "worst": round(min(pnls), 2) if pnls else None,
        "fees_paid": round(fees, 2),
    }


def period_pnl(series: Sequence[Dict[str, Any]], period_ms: int,
               start_equity: float) -> List[Dict[str, Any]]:
    """Change in equity per period (hour or day), from the hourly series.

    Each period's change is its last value minus the previous period's last
    value (the starting balance for the first), so the changes add up to the
    total.
    """
    buckets: Dict[int, float] = {}
    for row in series:
        bucket = row["hour_ms"] - row["hour_ms"] % period_ms
        buckets[bucket] = float(row["equity"])  # rows are in time order
    out = []
    previous = start_equity
    for bucket in sorted(buckets):
        close = buckets[bucket]
        out.append({"period_ms": bucket, "equity": round(close, 2),
                    "pnl": round(close - previous, 2)})
        previous = close
    return out


def reliability_note(hours: int, trades: int) -> Optional[str]:
    if trades < 30 or hours < 24 * 14:
        return (
            f"{trades} closed trades over {hours} hours: too few to tell skill "
            "from luck. Look again after at least 30 trades and two weeks."
        )
    return None


# ── Skill or luck ─────────────────────────────────────────────────────────────

MIN_EDGE_HOURS = 72


def _log_returns(values: List[float]) -> List[float]:
    return [math.log(b / a) for a, b in zip(values, values[1:]) if a > 0 and b > 0]


def probabilistic_sharpe(returns: List[float]) -> Optional[float]:
    """Probability that the true Sharpe ratio is above zero (Bailey and
    Lopez de Prado), allowing for a short sample, skew and fat tails."""
    n = len(returns)
    if n < MIN_EDGE_HOURS:
        return None
    mean = sum(returns) / n
    var = sum((r - mean) ** 2 for r in returns) / (n - 1)
    if var <= 0:
        return None
    sd = math.sqrt(var)
    sr = mean / sd
    skew = sum(((r - mean) / sd) ** 3 for r in returns) / n
    kurt = sum(((r - mean) / sd) ** 4 for r in returns) / n
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    if denom <= 0:
        return None
    z = sr * math.sqrt(n - 1) / math.sqrt(denom)
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def bootstrap_beats(excess: List[float], block: int = 24, draws: int = 2000,
                    seed: int = 7) -> Optional[float]:
    """Share of block-bootstrap resamples whose mean excess return is above
    zero. Blocks of a day keep the hour-to-hour dependence of the series."""
    import random

    n = len(excess)
    if n < MIN_EDGE_HOURS:
        return None
    rng = random.Random(seed)
    block = max(1, min(block, n // 3))
    above = 0
    for _ in range(draws):
        total, count = 0.0, 0
        while count < n:
            start = rng.randrange(n)
            for i in range(block):
                if count >= n:
                    break
                total += excess[(start + i) % n]
                count += 1
        if total > 0:
            above += 1
    return above / draws


MIN_EDGE_TRADES = 10


def edge(agent_series: List[Dict[str, Any]], bench_series: List[Dict[str, Any]],
         competitors: int = 1, trades: Optional[int] = None) -> Dict[str, Any]:
    """Evidence that an agent beats holding the benchmark, on matching hours."""
    bench = {r["hour_ms"]: float(r["equity"]) for r in bench_series}
    pairs = [(float(r["equity"]), bench[r["hour_ms"]])
             for r in agent_series if r["hour_ms"] in bench]
    hours = len(pairs)
    if hours <= MIN_EDGE_HOURS:
        return {"hours": hours, "read": f"needs more than {MIN_EDGE_HOURS} hours "
                                         f"of data, has {hours}"}
    mine = _log_returns([a for a, _ in pairs])
    theirs = _log_returns([b for _, b in pairs])
    excess = [a - b for a, b in zip(mine, theirs)]
    beats = bootstrap_beats(excess)
    psr = probabilistic_sharpe(mine)
    # With several agents, the best of them looks good by chance alone, so
    # the bar for "strong" rises with the number competing (Bonferroni).
    strong = 1 - 0.05 / max(1, competitors)
    if beats is None:
        read = "not enough data"
    elif beats >= strong:
        read = "strong evidence it beats holding BTC"
    elif beats >= 0.80:
        read = "some evidence it beats holding BTC, not conclusive"
    elif beats <= 1 - strong:
        read = "strong evidence it does worse than holding BTC"
    else:
        read = "no evidence either way yet: could be luck"
    # A smooth curve from two or three trades resamples as a sure thing; it is
    # not. Hourly returns say little until there are enough decisions behind them.
    few = trades is not None and trades < MIN_EDGE_TRADES
    if few and read.startswith(("strong", "some")):
        ahead = "ahead of" if "beats" in read else "behind"
        read = (f"{ahead} holding BTC so far, but on {trades} closed trade(s): "
                f"too few to call it skill (needs {MIN_EDGE_TRADES})")
    out = {
        "hours": hours,
        # Withheld under the trade minimum: "beats BTC in 99% of resamples"
        # next to three trades reads as a verdict it is not.
        "p_beats_buy_and_hold": round(beats, 3) if beats is not None and not few else None,
        "p_sharpe_above_zero": round(psr, 3) if psr is not None and not few else None,
        "bar_for_strong": round(strong, 4),
        "read": read,
    }
    if few:
        out["withheld"] = (f"the probabilities are shown from {MIN_EDGE_TRADES} "
                           f"closed trades; {trades} so far")
    return out


# ── Trade results in R ────────────────────────────────────────────────────────

def r_multiple(p: Dict[str, Any]) -> Optional[float]:
    """A closed trade's net result in units of the risk taken at its first
    stop: realised P&L / (|entry - first stop| x quantity). None without a
    first stop (or one at the entry price): the risk is then not known."""
    if p.get("realised_pnl") is None or p.get("initial_stop") is None:
        return None
    try:
        risk = abs(float(p["entry_price"]) - float(p["initial_stop"])) * float(p["quantity"])
    except (KeyError, TypeError, ValueError):
        return None
    if risk <= 0:
        return None
    return float(p["realised_pnl"]) / risk


def pct_of_notional(p: Dict[str, Any]) -> Optional[float]:
    """A closed trade's net result as a share of its size, in %."""
    try:
        notional = float(p.get("notional") or 0.0)
    except (TypeError, ValueError):
        return None
    if p.get("realised_pnl") is None or notional <= 0:
        return None
    return float(p["realised_pnl"]) / notional * 100


def r_stats(rs: Sequence[float]) -> Dict[str, Any]:
    """Expectancy and the spread of results, in R."""
    wins = [r for r in rs if r > 0]
    losses = [r for r in rs if r <= 0]

    def avg(xs: Sequence[float]) -> Optional[float]:
        return round(sum(xs) / len(xs), 2) if xs else None
    return {
        "trades_in_r": len(rs),
        "expectancy_r": avg(rs),
        "avg_win_r": avg(wins),
        "avg_loss_r": avg(losses),
        "best_r": round(max(rs), 2) if rs else None,
        "worst_r": round(min(rs), 2) if rs else None,
    }


def losing_streak(pnls: Sequence[float]) -> int:
    """Most losing trades in a row (a trade at zero counts as a loss)."""
    worst = run = 0
    for x in pnls:
        run = run + 1 if x <= 0 else 0
        worst = max(worst, run)
    return worst


_STEPS = (0.1, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0)


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    return sorted_values[min(len(sorted_values) - 1, max(0, round(q * (len(sorted_values) - 1))))]


def nice_step(values: Sequence[float], bins: int = 10) -> float:
    """A round bin width that spreads the middle 90% of ``values`` over at
    most ``bins`` bins."""
    if not values:
        return 1.0
    ordered = sorted(values)
    span = _quantile(ordered, 0.95) - _quantile(ordered, 0.05)
    return next((s for s in _STEPS if span / s <= bins), _STEPS[-1])


def histogram(values: Sequence[float], step: float, lo: Optional[float] = None,
              hi: Optional[float] = None) -> List[Dict[str, Any]]:
    """Counts of ``values`` in bins ``step`` wide, each centred on a multiple
    of ``step`` (so a stop-out at -1R lands in the -1 bin). Values past
    ``lo`` or ``hi`` are counted in the end bin, flagged ``or_less`` or
    ``or_more``. Empty bins in between are kept, so the bars sit on an even
    scale."""
    if not values or step <= 0:
        return []

    def clamp(c: float) -> float:
        if lo is not None:
            c = max(c, lo)
        if hi is not None:
            c = min(c, hi)
        return c
    centres = [round(v / step) * step for v in values]
    first, last = clamp(min(centres)), clamp(max(centres))
    count = int(round((last - first) / step)) + 1
    bins: List[Dict[str, Any]] = [{"at": round(first + i * step, 6), "count": 0, "wins": 0}
                                  for i in range(count)]
    for v, c in zip(values, centres):
        b = bins[int(round((clamp(c) - first) / step))]
        b["count"] += 1
        b["wins"] += 1 if v > 0 else 0
    if min(centres) < first:
        bins[0]["or_less"] = True
    if max(centres) > last:
        bins[-1]["or_more"] = True
    return bins


# ── Head to head, after AI cost ───────────────────────────────────────────────
#
# Firas's question: does a Claude agent beat a free rule bot once it has paid
# for the model? Each Claude agent is set against the other Claude agents,
# each rule bot, BTC buy-and-hold and doing nothing, on the hours both were
# recorded, measured from when the later of the two joined.

_HOUR_MS = 3_600_000
_DAY_MS = 24 * _HOUR_MS
# A resample costs one step per day-block; long series get fewer resamples
# (never under 500) so a year-long arena stays quick.
H2H_DRAWS = 2000
H2H_WORK = 200_000
_BOOT_CACHE: Dict[tuple, float] = {}


def after_cost(series: Sequence[Dict[str, Any]],
               runs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Hourly equity less the AI cost of every run started by that hour."""
    costs = sorted((int(r["started_ms"]), float(r.get("cost_usd") or 0.0)) for r in runs)
    out, spent, i = [], 0.0, 0
    for row in series:
        while i < len(costs) and costs[i][0] <= row["at_ms"]:
            spent += costs[i][1]
            i += 1
        out.append({**row, "equity": float(row["equity"]) - spent,
                    "equity_before_cost": float(row["equity"]), "ai_cost": spent})
    return out


def block_bootstrap_beats(excess: Sequence[float], block: int = 24,
                          draws: int = H2H_DRAWS, seed: int = 7,
                          max_work: int = H2H_WORK) -> Optional[float]:
    """Share of resamples whose total excess return is above zero.

    The same resampling as bootstrap_beats (circular blocks of a day, which
    keep the hour-to-hour dependence), summed from prefix sums so a resample
    costs one step per block rather than one per hour. Cached on its inputs:
    the same hours give the same answer."""
    import random

    n = len(excess)
    if n < 2:
        return None
    block = max(1, min(block, n // 3))
    full, rem = divmod(n, block)
    per_draw = full + (1 if rem else 0)
    draws = max(500, min(draws, max_work // per_draw))
    key = (block, draws, seed, n, hash(tuple(excess)))
    hit = _BOOT_CACHE.get(key)
    if hit is not None:
        return hit
    prefix = [0.0]
    for x in list(excess) * 2:
        prefix.append(prefix[-1] + x)
    rng = random.Random(seed)
    above = 0
    for _ in range(draws):
        total = 0.0
        for _ in range(full):
            s = rng.randrange(n)
            total += prefix[s + block] - prefix[s]
        if rem:
            s = rng.randrange(n)
            total += prefix[s + rem] - prefix[s]
        if total > 1e-12:  # prefix sums round: a flat series is not "above"
            above += 1
    share = above / draws
    if len(_BOOT_CACHE) > 2000:
        _BOOT_CACHE.clear()
    _BOOT_CACHE[key] = share
    return share


def _r2(x: Optional[float]) -> Optional[float]:
    """Two decimals, and never "-0.0" on the page."""
    return None if x is None else round(x, 2) + 0.0


def beta_and_correlation(xs: Sequence[float], ys: Sequence[float]
                         ) -> Tuple[Optional[float], Optional[float]]:
    """Beta of ``xs`` on ``ys`` and their correlation, from paired returns.
    A flat ``xs`` has beta 0 and no correlation; a flat ``ys`` has neither."""
    n = len(xs)
    if n < 3 or n != len(ys):
        return None, None
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (n - 1)
    vx = sum((x - mx) ** 2 for x in xs) / (n - 1)
    vy = sum((y - my) ** 2 for y in ys) / (n - 1)
    if vy <= 1e-18:
        return None, None
    beta = cov / vy
    corr = cov / math.sqrt(vx * vy) if vx > 1e-18 else None
    return beta, (max(-1.0, min(1.0, corr)) if corr is not None else None)


def _paired_returns(a: Sequence[float], b: Sequence[float], log: bool
                    ) -> Tuple[List[float], List[float]]:
    """Hour-to-hour returns of two aligned series, where both are positive."""
    ra, rb = [], []
    for i in range(1, len(a)):
        if a[i - 1] > 0 and a[i] > 0 and b[i - 1] > 0 and b[i] > 0:
            if log:
                ra.append(math.log(a[i] / a[i - 1]))
                rb.append(math.log(b[i] / b[i - 1]))
            else:
                ra.append(a[i] / a[i - 1] - 1)
                rb.append(b[i] / b[i - 1] - 1)
    return ra, rb


def _verdict(p: float, bar: float, vs: str) -> Tuple[str, str]:
    if p >= bar:
        return "ahead", f"strong evidence it beats {vs} after AI cost"
    if p >= 0.80:
        return "likely ahead", f"some evidence it beats {vs} after AI cost, not conclusive"
    if p <= 1 - bar:
        return "behind", f"strong evidence it does worse than {vs} after AI cost"
    if p <= 0.20:
        return ("likely behind",
                f"some evidence it does worse than {vs} after AI cost, not conclusive")
    return "unclear", "no evidence either way yet: could be luck"


def _pct(new: float, old: float) -> Optional[float]:
    return round((new / old - 1) * 100, 2) if old > 0 else None


def _days_ahead(hours: Sequence[int], a: Sequence[float], b: Sequence[float],
                now_ms: int) -> Tuple[int, int]:
    """Completed UTC days compared, and on how many ``a`` gained more than
    ``b``. ``a`` and ``b`` hold the starting pair at index 0, then one value
    per hour in ``hours``; a day runs from the value before it (the start,
    for the first) to its own last hour. The day in progress is left out."""
    days = ahead = prev = i = 0
    while i < len(hours):
        day = hours[i] // _DAY_MS
        while i + 1 < len(hours) and hours[i + 1] // _DAY_MS == day:
            i += 1
        if (day + 1) * _DAY_MS > now_ms:
            break
        end = i + 1
        if a[prev] > 0 and b[prev] > 0:
            days += 1
            ahead += 1 if a[end] / a[prev] > b[end] / b[prev] * (1 + 1e-12) else 0
        prev, i = end, i + 1
    return days, ahead


def compare(mine: Dict[str, Any], theirs: Dict[str, Any], vs: str, trades: int,
            bar: float, now_ms: int, flat: bool = False,
            base: Optional[Dict[str, Any]] = None,
            trades_who: Optional[str] = None) -> Dict[str, Any]:
    """One cell: an agent (``mine``) against one opponent (``theirs``) on the
    hours both were recorded. Each is ``{"net": {hour: equity after AI cost},
    "raw": {hour: equity}}``; ``flat`` marks doing nothing (no returns to
    correlate). ``vs`` names the opponent in the read ("holding BTC").

    ``base`` is where both stood when the comparison starts, ``{"mine",
    "theirs", "at_ms"}``: for an agent at its join, the starting balance with
    no AI cost yet. Its first recorded hour already holds that hour's moves,
    fees and runs, so measuring from there would drop them. Without a base,
    the first common hour is the start. ``trades_who`` names whose closed
    trades ``trades`` counts, when not the agent's own."""
    from tradingview_mcp.core.arena import store

    hours = sorted(h for h in mine["net"] if h in theirs["net"])
    n = len(hours)
    cell: Dict[str, Any] = {"hours": n}
    a = [mine["net"][h] for h in hours]
    b = [theirs["net"][h] for h in hours]
    if base is not None:  # index 0 is the start, then one value per hour
        a, b, timed, start_ms = ([float(base["mine"])] + a, [float(base["theirs"])] + b,
                                 hours, int(base["at_ms"]))
    else:
        timed, start_ms = hours[1:], (hours[0] if hours else None)
    if len(a) < 2:
        cell.update(verdict="too early", p_ahead=None,
                    read=f"too early: {n} h together, needs more than {MIN_EDGE_HOURS}")
        return cell
    ar, br = _pct(a[-1], a[0]), _pct(b[-1], b[0])
    ahead = sum(1 for i in range(1, len(a)) if a[0] > 0 and b[0] > 0
                and a[i] / a[0] > b[i] / b[0] * (1 + 1e-12))
    days, days_ahead = _days_ahead(timed, a, b, now_ms)
    cell.update({
        "from": store.iso(start_ms), "to": store.iso(hours[-1]),
        "agent_return_pct": ar, "opponent_return_pct": br,
        "gap_pct": round(ar - br, 2) if ar is not None and br is not None else None,
        "hours_ahead_pct": round(ahead / (len(a) - 1) * 100, 1),
        "days_compared": days,
        "days_ahead_pct": round(days_ahead / days * 100, 1) if days else None,
        "correlation": None, "p_ahead": None,
    })
    if n <= MIN_EDGE_HOURS:
        cell.update(verdict="too early",
                    read=f"too early: {n} h together, needs more than {MIN_EDGE_HOURS}")
        return cell
    if not flat:
        _, corr = beta_and_correlation(*_paired_returns(
            [mine["raw"][h] for h in hours], [theirs["raw"][h] for h in hours], log=False))
        cell["correlation"] = _r2(corr)
    # Completed hours only: the newest hour is rewritten on every tick until
    # it closes, and leaving it out keeps the read (and its cache) still. The
    # step from the start to the first hour counts: it holds the first fees.
    settled = len(timed) if timed[-1] + _HOUR_MS <= now_ms else len(timed) - 1
    ra, rb = _paired_returns(a[:settled + 1], b[:settled + 1], log=True)
    p = block_bootstrap_beats([x - y for x, y in zip(ra, rb)])
    if trades < MIN_EDGE_TRADES:
        who = f"{trades_who} has " if trades_who else ""
        cell.update(verdict="too early",
                    read=f"too early: {who}{trades} closed trade(s), needs {MIN_EDGE_TRADES}")
        return cell
    if p is None:
        cell.update(verdict="too early", read="too early: not enough completed hours")
        return cell
    verdict, read = _verdict(p, bar, vs)
    cell.update(p_ahead=round(p, 3), verdict=verdict, read=read)
    return cell


def _closed_count(space: str) -> int:
    """Closed trades in an agent's wallet, read in its own space (0 if the
    wallet cannot be read)."""
    from tradingview_mcp.core.arena import service
    from tradingview_mcp.core.services import paper_store

    def read() -> int:
        paper_store.select_wallet(None)
        if not paper_store.db_path(None).exists():
            return 0
        return len(paper_store.list_positions(paper_store.CLOSED))
    try:
        return int(service.in_space(space, read))
    except Exception:  # noqa: BLE001  an unreadable wallet counts as no trades
        return 0


def _joined_ms(record: Dict[str, Any], agent: Dict[str, Any],
               rows: Sequence[Dict[str, Any]]) -> int:
    """When an agent's race began: its join, or the arena's start if it
    joined before. Never after its first recorded value (a record that says
    otherwise is read from the hour of that value)."""
    joined = max(int(agent.get("created_ms") or 0), int(record["starts_ms"]))
    if rows and joined > int(rows[0]["at_ms"]):
        joined = int(rows[0]["hour_ms"])
    return joined


def _value_at(line: Dict[str, Any], at_ms: int, start: float) -> float:
    """A line's equity after AI cost at ``at_ms``: its last value recorded by
    then, or the starting balance if it had none."""
    value = start
    for row in line["rows"]:
        if row["at_ms"] > at_ms:
            break
        value = row["equity"]
    return value


def _pair_base(mine: Dict[str, Any], theirs: Dict[str, Any],
               start: float) -> Dict[str, Any]:
    """Where two agents stood when the later of them joined: that one at the
    starting balance, the other at its value then. Both are measured from
    the same moment, and the newcomer's first hour (fees, first move, first
    runs) counts."""
    at = max(mine["joined"], theirs["joined"])

    def base(line: Dict[str, Any]) -> float:
        return start if line["joined"] >= at else _value_at(line, at, start)
    return {"mine": base(mine), "theirs": base(theirs), "at_ms": at}


def head_to_head(arena: Any, trade_counts: Optional[Dict[str, int]] = None,
                 now_ms: Optional[int] = None) -> Dict[str, Any]:
    """Each Claude agent against the other Claude agents, each rule bot, BTC
    buy-and-hold and doing nothing, after AI cost, from the arena's recorded
    hours. Each pair is measured from when the later of the two joined, the
    same start the leaderboard uses.

    ``arena`` is a name or an arena record; ``trade_counts`` maps agent names
    to closed trades when the caller has them (otherwise each wallet is read).
    """
    from tradingview_mcp.core.arena import rulebots, service, store
    from tradingview_mcp.core.errors import ErrorCode, make_error

    record = arena if isinstance(arena, dict) else (
        store.get_arena((arena or "").strip().lower()) if store.db_path().exists() else None)
    if not record:
        return make_error(ErrorCode.RECORD_NOT_FOUND, f"No arena {arena!r}.",
                          retryable=False)
    now = now_ms if now_ms is not None else store.now_ms()
    start = float(record["starting_balance"])
    agents = store.list_agents(record["id"])
    lines: Dict[str, Dict[str, Any]] = {}
    for agent in agents:
        runs = store.list_runs(agent["id"], 100_000)
        rows = after_cost(store.equity_series(record["id"], agent["id"]), runs)
        lines[agent["name"]] = {
            "net": {r["hour_ms"]: r["equity"] for r in rows},
            "raw": {r["hour_ms"]: r["equity_before_cost"] for r in rows},
            "rows": rows,
            "joined": _joined_ms(record, agent, rows),
            "ai_cost": sum(float(r.get("cost_usd") or 0.0) for r in runs),
        }
    bench_rows = store.equity_series(record["id"], 0)
    bench = {"net": {r["hour_ms"]: float(r["equity"]) for r in bench_rows}}
    bench["raw"] = bench["net"]
    claude = [a for a in agents if not rulebots.is_rule(a.get("model"))]
    bots = [a for a in agents if rulebots.is_rule(a.get("model"))]
    # With two Claude agents or more, they are columns too: which model wins
    # after paying for itself. A lone agent gets no column for itself.
    rivals = claude if len(claude) > 1 else []
    columns = ([{"name": a["name"], "kind": "claude agent", "model": a.get("model")}
                for a in rivals]
               + [{"name": b["name"], "kind": "rule bot", "model": b.get("model")} for b in bots]
               + [{"name": "BTC buy & hold", "kind": "benchmark"},
                  {"name": "Do nothing", "kind": "benchmark"}])
    # Every cell is a test: with many, one looks good by chance alone, so the
    # bar for "strong" rises with their number (Bonferroni), as in edge(). A
    # pair of Claude agents is one test, read from either side.
    tests = len(claude) * (len(bots) + 2) + len(rivals) * (len(rivals) - 1) // 2
    bar = 1 - 0.05 / max(1, tests)
    counts: Dict[str, int] = {}
    for agent in claude:
        name = agent["name"]
        if trade_counts is not None and name in trade_counts:
            counts[name] = int(trade_counts[name] or 0)
        else:
            counts[name] = _closed_count(agent["space"])
    rows_out = []
    for agent in claude:
        name = agent["name"]
        mine = lines[name]
        trades = counts[name]
        flat = {"net": {h: start for h in mine["net"]}}
        flat["raw"] = flat["net"]
        at_join = {"mine": start, "at_ms": mine["joined"]}
        btc_base = service._join_baseline(record, {**agent, "created_ms": mine["joined"]},
                                          bench_rows)
        cells = []
        for rival in rivals:
            other = rival["name"]
            if other == name:
                cells.append({"vs": other, "self": True, "verdict": None,
                              "read": "the agent itself"})
                continue
            # Both sides after AI cost; the verdict waits for the thinner of
            # the two records, so the mirror cell reads the same.
            fewer = min(trades, counts[other])
            cells.append({"vs": other, **compare(
                mine, lines[other], other, fewer, bar, now,
                base=_pair_base(mine, lines[other], start),
                trades_who=other if counts[other] < trades else None)})
        for bot in bots:
            cells.append({"vs": bot["name"], **compare(
                mine, lines[bot["name"]], bot["name"], trades, bar, now,
                base=_pair_base(mine, lines[bot["name"]], start))})
        cells.append({"vs": "BTC buy & hold", **compare(
            mine, bench, "holding BTC", trades, bar, now,
            base={**at_join, "theirs": btc_base})})
        cells.append({"vs": "Do nothing", **compare(
            mine, flat, "doing nothing", trades, bar, now, flat=True,
            base={**at_join, "theirs": start})})
        hours = sorted(h for h in mine["raw"] if h in bench["raw"])
        beta = corr = None
        if len(hours) > MIN_EDGE_HOURS:
            beta, corr = beta_and_correlation(*_paired_returns(
                [mine["raw"][h] for h in hours], [bench["raw"][h] for h in hours], log=False))
        rows_out.append({
            "agent": name,
            "model": agent.get("model"),
            "retired": bool(agent.get("retired_ms")),
            "closed_trades": trades,
            "ai_cost_usd": round(mine["ai_cost"], 2),
            "hours": len(mine["net"]),
            "beta_to_btc": _r2(beta),
            "correlation_to_btc": _r2(corr),
            **({} if len(hours) > MIN_EDGE_HOURS else {
                "beta_note": f"too early: {len(hours)} h with BTC, needs more than "
                             f"{MIN_EDGE_HOURS}"}),
            "cells": cells,
        })
    out: Dict[str, Any] = {
        "arena": record["name"],
        "columns": columns,
        "rows": rows_out,
        "bar_for_strong": round(bar, 4),
        "minimums": {"hours_together_more_than": MIN_EDGE_HOURS,
                     "closed_trades": MIN_EDGE_TRADES},
        "how_to_read": (
            "Each Claude agent's equity has the AI cost of every run started by "
            "that hour taken off (estimated from token counts; rule bots cost "
            "nothing). Each pair is measured from when the later of the two "
            "joined (from the starting balance, as on the leaderboard), then on "
            "the hours both were recorded: gap_pct is the agent's return minus "
            "the other's, in points; hours_ahead_pct the share of those hours "
            "it was ahead; days_ahead_pct the share of completed UTC days it "
            "gained more; p_ahead the share of day-block bootstrap resamples of "
            "the hourly difference that come out above zero (completed hours). "
            f"p_ahead needs more than {MIN_EDGE_HOURS} hours together and "
            f"{MIN_EDGE_TRADES} closed trades (for two Claude agents, each); "
            "before that the cell says too early. 'Strong' needs p_ahead above "
            "bar_for_strong, which rises with the number of comparisons. Beta "
            "and correlation use hourly returns before AI cost: beta 1 moves "
            "like holding BTC, 0 not at all."
        ),
        "as_of": store.iso(now),
        "display_hint": (
            "If the person is looking at this, draw a matrix: Claude agents as "
            "rows; the other Claude agents, rule bots, BTC buy & hold and doing "
            "nothing as columns (an agent's own cell is '–'); each cell the gap "
            "after AI cost, green or red, with its verdict. Say 'too early' "
            "plainly where it applies, and give each agent's beta to BTC."
        ),
    }
    if not claude:
        out["note"] = "No Claude agents in this arena yet: nothing to compare."
    elif not bots:
        out["note"] = ("No rule bots in this arena: add one (arena_templates lists "
                       "them) to compare with a free strategy.")
    return out
