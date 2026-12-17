"""
Forex AI Assistant engine. Market data comes from Yahoo Finance (free, no account needed).

What it does:
  - latest price for a market
  - candles with indicators (SMA20, SMA50, RSI14, ATR14)
  - this week's economic calendar
  - RULE-BASED trade signals (BUY / SELL / NO TRADE) for the whole market:
    28 forex pairs, gold, silver, major indices and crypto
  - Claude explains the signals and checks for news risk
  - every signal is logged to signals_log.csv so you can see how they did

It does NOT place trades. It only reads data.

Terminal commands (when you run this file directly):
  scan H1          scan the whole market on the H1 chart and rank the signals
  signal EURUSD H4 signal for one market
  results          check how logged signals turned out (win / loss / still open)
  help / quit

Setup for terminal use:
  pip install -r requirements.txt
  set the environment variable ANTHROPIC_API_KEY
  python forex_ai.py
"""

import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
import requests

VERSION = "3 (Yahoo Finance)"
MODEL = "claude-sonnet-5-5"
ANTHROPIC_KEY = os.environ.get("ANTHROPIC_API_KEY")

SIGNALS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "signals_log.csv")

GRANULARITIES = ["M1", "M5", "M15", "M30", "H1", "H4", "D", "W"]

# timeframe -> (Yahoo interval, how much history to download, resample rule, seconds per candle)
YF_MAP = {
    "M1": ("1m", "5d", None, 60),
    "M5": ("5m", "5d", None, 300),
    "M15": ("15m", "10d", None, 900),
    "M30": ("30m", "30d", None, 1800),
    "H1": ("60m", "60d", None, 3600),
    "H4": ("60m", "120d", "4h", 14400),
    "D": ("1d", "2y", None, 86400),
    "W": ("1wk", "10y", None, 604800),
}

# ---- Markets to scan. Edit this list freely. Names use the format EUR_USD. ----
FOREX_PAIRS = [
    # majors
    "EUR_USD", "GBP_USD", "USD_JPY", "USD_CHF", "AUD_USD", "USD_CAD", "NZD_USD",
    # EUR crosses
    "EUR_GBP", "EUR_JPY", "EUR_CHF", "EUR_AUD", "EUR_CAD", "EUR_NZD",
    # GBP crosses
    "GBP_JPY", "GBP_CHF", "GBP_AUD", "GBP_CAD", "GBP_NZD",
    # others
    "AUD_JPY", "AUD_CHF", "AUD_CAD", "AUD_NZD",
    "CAD_JPY", "CAD_CHF", "CHF_JPY",
    "NZD_JPY", "NZD_CHF", "NZD_CAD",
]
OTHER_MARKETS = [
    "XAU_USD", "XAG_USD",  # gold, silver
    "US30_USD", "NAS100_USD", "SPX500_USD", "DE30_EUR", "UK100_GBP",  # indices
    "BTC_USD", "ETH_USD",  # crypto
]
WATCHLIST = FOREX_PAIRS + OTHER_MARKETS

# Our market names -> Yahoo Finance symbols (forex pairs follow the pattern EURUSD=X).
YF_SYMBOLS = {
    "XAU_USD": "GC=F",       # gold futures
    "XAG_USD": "SI=F",       # silver futures
    "US30_USD": "^DJI",      # Dow Jones
    "NAS100_USD": "^NDX",    # Nasdaq 100
    "SPX500_USD": "^GSPC",   # S&P 500
    "DE30_EUR": "^GDAXI",    # DAX
    "UK100_GBP": "^FTSE",    # FTSE 100
    "BTC_USD": "BTC-USD",
    "ETH_USD": "ETH-USD",
}

NOT_FOREX = {"XAU", "XAG", "XPT", "XPD", "XCU", "BTC", "ETH", "LTC", "BCH"}

# ---- Signal rules (simple and fixed, so the same data always gives the same signal) ----
SL_ATR = 1.5   # stop-loss distance = 1.5 x ATR
TP_ATR = 3.0   # take-profit distance = 3.0 x ATR  (risk:reward 1:2)

DATA_NOTE = "Yahoo Finance data: free, can be delayed, and has no bid/ask spread."

SYSTEM_PROMPT = """You are a forex trading assistant. You help the user understand markets: technical analysis, fundamentals, economic news, risk management and position sizing.

Rules:
- Use the tools to get prices, candles, signals and the economic calendar. Never invent prices, levels or news.
- Market data comes from Yahoo Finance: free, it can be delayed, and it has no bid/ask spread. Mention this when precision matters (for example, exact entries). Real fills at a broker will differ.
- Signals from get_signal and scan_market are RULE-BASED (trend from SMA20/SMA50, RSI filter, ATR stops). Present their levels exactly as given. You may explain them, point out risks, and check the calendar for news on the currencies involved, but do not change the levels unless the user asks.
- The signal score ranks how clean the trend setup is. It is NOT a probability of winning. Say so if asked.
- Be clear and concise. Explain your reasoning step by step.
- Never promise profits or guarantee outcomes. Always mention risk management (stop-loss, small risk per trade).
- You are not a financial advisor. This is educational analysis, and the user is testing on a demo account.
- You cannot place trades."""

TOOLS = [
    {
        "name": "get_live_price",
        "description": "Get the latest price for a market (Yahoo Finance, may be delayed, no spread).",
        "input_schema": {
            "type": "object",
            "properties": {
                "instrument": {"type": "string", "description": "Market like EUR_USD, USD_JPY, XAU_USD, US30_USD"}
            },
            "required": ["instrument"],
        },
    },
    {
        "name": "get_candles",
        "description": (
            "Get recent candles for a market plus computed indicators (SMA20, SMA50, RSI14, ATR14, "
            "period high/low). Use for trend and level analysis."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "instrument": {"type": "string", "description": "Market like EUR_USD"},
                "granularity": {"type": "string", "enum": GRANULARITIES, "description": "Candle size. Default H1."},
                "count": {"type": "integer", "description": "Number of candles (20 to 200). Default 100."},
            },
            "required": ["instrument"],
        },
    },
    {
        "name": "get_signal",
        "description": (
            "Get the rule-based trade signal (BUY, SELL or NO TRADE) for ONE market, with entry, "
            "stop-loss, take-profit and a setup score."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "instrument": {"type": "string", "description": "Market like EUR_USD or XAU_USD"},
                "granularity": {"type": "string", "enum": GRANULARITIES, "description": "Chart timeframe. Default H1."},
            },
            "required": ["instrument"],
        },
    },
    {
        "name": "scan_market",
        "description": (
            "Scan the whole watchlist (28 forex pairs, gold, silver, indices, crypto) and return the best "
            "rule-based signals ranked by setup score. Use for 'what is the best setup right now?'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "granularity": {"type": "string", "enum": GRANULARITIES, "description": "Chart timeframe. Default H1."},
                "top_n": {"type": "integer", "description": "How many top signals to return. Default 5."},
            },
        },
    },
    {
        "name": "get_economic_calendar",
        "description": "Get this week's economic calendar events, optionally filtered by currency and minimum impact.",
        "input_schema": {
            "type": "object",
            "properties": {
                "currency": {"type": "string", "description": "Currency code like USD. Optional."},
                "impact": {"type": "string", "enum": ["High", "Medium", "Low"], "description": "Minimum impact. Default Medium."},
            },
        },
    },
]


# ---------- helpers ----------

def norm_instrument(s):
    s = str(s).upper().replace("/", "_").replace("-", "_").replace(" ", "")
    if "_" not in s and len(s) == 6:
        s = s[:3] + "_" + s[3:]
    return s


def norm_gran(g):
    g = str(g or "H1").upper()
    g = {"D1": "D", "W1": "W", "DAILY": "D", "WEEKLY": "W"}.get(g, g)
    if g not in GRANULARITIES:
        raise ValueError("Timeframe must be one of: " + ", ".join(GRANULARITIES))
    return g


def is_forex(inst):
    a, _, b = inst.partition("_")
    return len(a) == 3 and len(b) == 3 and a not in NOT_FOREX


def pip_size(inst):
    """Pip size for forex pairs; None for gold, indices and crypto."""
    if not is_forex(inst):
        return None
    return 0.01 if inst.endswith("_JPY") else 0.0001


def decimals(inst):
    if not is_forex(inst):
        return 2
    return 3 if inst.endswith("_JPY") else 5


def dist_text(inst, d):
    ps = pip_size(inst)
    return f"{d / ps:.1f} pips" if ps else f"{d:.2f} pts"


def yf_symbol(inst):
    if inst in YF_SYMBOLS:
        return YF_SYMBOLS[inst]
    if is_forex(inst):
        a, b = inst.split("_")
        return f"{a}{b}=X"
    raise ValueError(f"Unknown market {inst}. Use names like EUR_USD, XAU_USD or US30_USD.")


def sma(values, n):
    return sum(values[-n:]) / n if len(values) >= n else None


def rsi(closes, n=14):
    if len(closes) < n + 1:
        return None
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0))
        losses.append(max(-d, 0))
    avg_gain = sum(gains[:n]) / n
    avg_loss = sum(losses[:n]) / n
    for i in range(n, len(gains)):  # Wilder smoothing
        avg_gain = (avg_gain * (n - 1) + gains[i]) / n
        avg_loss = (avg_loss * (n - 1) + losses[i]) / n
    if avg_loss == 0:
        return 100.0
    return 100 - 100 / (1 + avg_gain / avg_loss)


def atr(highs, lows, closes, n=14):
    if len(closes) < n + 1:
        return None
    trs = []
    for i in range(1, len(closes)):
        trs.append(max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1])))
    a = sum(trs[:n]) / n
    for t in trs[n:]:
        a = (a * (n - 1) + t) / n
    return a


# ---------- market data (Yahoo Finance) ----------

def _history(symbol, interval, period=None, start=None):
    """Download candles from Yahoo Finance as a DataFrame indexed by UTC time."""
    try:
        import yfinance as yf

        t = yf.Ticker(symbol)
        if start:
            df = t.history(start=start, interval=interval, auto_adjust=False, actions=False)
        else:
            df = t.history(period=period, interval=interval, auto_adjust=False, actions=False)
    except Exception as e:
        raise RuntimeError(f"Yahoo Finance error for {symbol}: {e}")
    if df is None or df.empty:
        raise RuntimeError(f"No data from Yahoo Finance for {symbol}")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    return df


def _candles_df(inst, gran, start=None):
    interval, period, resample, secs = YF_MAP[gran]
    df = _history(yf_symbol(inst), interval, period=period, start=start)
    if resample:
        df = (
            df.resample(resample, label="left", closed="left")
            .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
            .dropna()
        )
    return df, secs


def fetch_ohlc(inst, gran, count):
    """Completed candles as parallel lists, plus the latest price and whether the market looks open."""
    df, secs = _candles_df(inst, gran)
    now = pd.Timestamp.now(tz="UTC")
    done = df[df.index + pd.Timedelta(seconds=secs) <= now].tail(count)
    age = (now - df.index[-1]).total_seconds()
    return {
        "time": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in done.index],
        "o": done["Open"].astype(float).tolist(),
        "h": done["High"].astype(float).tolist(),
        "l": done["Low"].astype(float).tolist(),
        "c": done["Close"].astype(float).tolist(),
        "live_price": float(df["Close"].iloc[-1]),
        "market_open": age <= max(3 * secs, 7200),
    }


# ---------- tools ----------

def get_live_price(instrument):
    inst = norm_instrument(instrument)
    df = _history(yf_symbol(inst), "1m", period="5d")
    ts = df.index[-1]
    minutes = (pd.Timestamp.now(tz="UTC") - ts).total_seconds() / 60
    return {
        "instrument": inst,
        "price": round(float(df["Close"].iloc[-1]), decimals(inst)),
        "time": ts.strftime("%Y-%m-%d %H:%M UTC"),
        "minutes_old": round(minutes),
        "note": DATA_NOTE,
    }


def get_candles(instrument, granularity="H1", count=100):
    inst = norm_instrument(instrument)
    gran = norm_gran(granularity)
    count = max(20, min(200, int(count or 100)))
    d = fetch_ohlc(inst, gran, count)
    cl, h, l = d["c"], d["h"], d["l"]
    if len(cl) < 20:
        return {"error": "Not enough completed candles returned."}
    a = atr(h, l, cl)
    ps = pip_size(inst)
    dp = decimals(inst)

    def r(x):
        return None if x is None else round(x, dp)

    rs = rsi(cl)
    return {
        "instrument": inst,
        "granularity": gran,
        "candles_used": len(cl),
        "last_close": r(cl[-1]),
        "latest_price": r(d["live_price"]),
        "market_open": d["market_open"],
        "sma20": r(sma(cl, 20)),
        "sma50": r(sma(cl, 50)),
        "rsi14": None if rs is None else round(rs, 1),
        "atr14": r(a),
        "atr14_in_pips": None if (a is None or not ps) else round(a / ps, 1),
        "period_high": r(max(h)),
        "period_low": r(min(l)),
        "last_10_candles": [
            {"time": d["time"][i][:16], "o": r(d["o"][i]), "h": r(h[i]), "l": r(l[i]), "c": r(cl[i])}
            for i in range(-10, 0)
        ],
        "note": DATA_NOTE,
    }


def get_economic_calendar(currency=None, impact="Medium"):
    r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", timeout=15)
    if r.status_code != 200:
        return {"error": "Calendar source unavailable right now."}
    rank = {"Low": 1, "Medium": 2, "High": 3}
    minimum = rank.get(impact, 2)
    cur = currency.upper() if currency else None
    events = [
        {
            "date": e.get("date"),
            "currency": e.get("country"),
            "event": e.get("title"),
            "impact": e.get("impact"),
            "forecast": e.get("forecast"),
            "previous": e.get("previous"),
        }
        for e in r.json()
        if rank.get(e.get("impact"), 0) >= minimum and (not cur or e.get("country") == cur)
    ][:40]
    return {"count": len(events), "events": events}


# ---------- signals ----------

def compute_signal(inst, gran="H1"):
    """Fixed rules. Same data in, same signal out.

    BUY : price > SMA20 > SMA50, SMA20 rising, RSI between 45 and 68
    SELL: price < SMA20 < SMA50, SMA20 falling, RSI between 32 and 55
    Stop = 1.5 x ATR, target = 3 x ATR (risk:reward 1:2).
    """
    inst = norm_instrument(inst)
    gran = norm_gran(gran)
    out = {"instrument": inst, "granularity": gran, "signal": "NO TRADE", "reason": "", "score": 0}

    d = fetch_ohlc(inst, gran, 120)
    cl, h, l = d["c"], d["h"], d["l"]
    if len(cl) < 60:
        out["reason"] = "Not enough candle history"
        return out

    s20, s50, s20_prev = sma(cl, 20), sma(cl, 50), sma(cl[:-5], 20)
    rs, a = rsi(cl), atr(h, l, cl)
    dp = decimals(inst)
    out["candle_time"] = d["time"][-1]
    out["rsi"] = round(rs, 1)
    out["atr"] = round(a, dp + 1)

    up = cl[-1] > s20 > s50 and s20 > s20_prev
    down = cl[-1] < s20 < s50 and s20 < s20_prev
    out["trend"] = "UP" if up else "DOWN" if down else "MIXED"

    if not d["market_open"]:
        out["reason"] = "Market looks closed right now (no recent price movement)"
        return out

    side = None
    if up:
        if 45 <= rs <= 68:
            side = "BUY"
        else:
            out["reason"] = f"Uptrend, but RSI {rs:.0f} is outside the 45-68 entry zone"
    elif down:
        if 32 <= rs <= 55:
            side = "SELL"
        else:
            out["reason"] = f"Downtrend, but RSI {rs:.0f} is outside the 32-55 entry zone"
    else:
        out["reason"] = "No clear trend (price, SMA20 and SMA50 are not aligned)"
    if not side:
        return out

    entry = d["live_price"]
    sl_d, tp_d = SL_ATR * a, TP_ATR * a
    sign = 1 if side == "BUY" else -1
    strength = abs(s20 - s50) / a
    bonus = 15 if (side == "BUY" and 50 <= rs <= 62) or (side == "SELL" and 38 <= rs <= 50) else 0
    out.update(
        signal=side,
        entry=round(entry, dp),
        sl=round(entry - sign * sl_d, dp),
        tp=round(entry + sign * tp_d, dp),
        sl_distance=dist_text(inst, sl_d),
        tp_distance=dist_text(inst, tp_d),
        rr="1:2",
        score=min(100, int(strength * 30) + bonus),
        reason="Trend and RSI aligned",
    )
    return out


def log_signals(signals):
    try:
        return _write_signals(signals)
    except OSError:  # e.g. a read-only folder: skip logging instead of crashing
        return 0


def _write_signals(signals):
    """Save BUY/SELL signals to the CSV (one row per market/timeframe/candle)."""
    fields = ["logged_at", "candle_time", "instrument", "granularity", "signal", "entry", "sl", "tp", "score"]
    seen = set()
    exists = os.path.exists(SIGNALS_FILE)
    if exists:
        with open(SIGNALS_FILE, newline="") as f:
            seen = {(r["instrument"], r["granularity"], r["candle_time"]) for r in csv.DictReader(f)}
    new_rows = [
        s for s in signals
        if s["signal"] in ("BUY", "SELL") and (s["instrument"], s["granularity"], s["candle_time"]) not in seen
    ]
    if not new_rows:
        return 0
    with open(SIGNALS_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        for s in new_rows:
            w.writerow({"logged_at": now, **{k: s[k] for k in fields[1:]}})
    return len(new_rows)


def get_signal(instrument, granularity="H1"):
    sig = compute_signal(instrument, granularity)
    log_signals([sig])
    return sig


def scan_market(granularity="H1", top_n=None):
    gran = norm_gran(granularity)
    errors = {}

    def work(inst):
        try:
            return compute_signal(inst, gran)
        except Exception as e:
            errors[inst] = str(e)
            return None

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(work, WATCHLIST))

    good = [r for r in results if r is not None]
    if not good:
        first = next(iter(errors.values()), "unknown problem")
        raise RuntimeError("Could not get market data from Yahoo Finance. " + first)
    skipped = [i for i in WATCHLIST if i in errors]
    signals = sorted((r for r in good if r["signal"] != "NO TRADE"), key=lambda r: r["score"], reverse=True)
    log_signals(signals)
    return {
        "granularity": gran,
        "scanned": len(good),
        "no_trade_count": len(good) - len(signals),
        "skipped_unavailable": skipped,
        "signals": signals[:top_n] if top_n else signals,
    }


def results_data():
    """Check how every logged signal turned out, using candles after the signal.
    Returns None if nothing has been logged yet."""
    if not os.path.exists(SIGNALS_FILE):
        return None
    with open(SIGNALS_FILE, newline="") as f:
        rows = list(csv.DictReader(f))
    wins = losses = still_open = 0
    net_r = 0.0
    lines = []
    now = pd.Timestamp.now(tz="UTC")
    for r in rows:
        entry, sl, tp = float(r["entry"]), float(r["sl"]), float(r["tp"])
        buy = r["signal"] == "BUY"
        risk = abs(entry - sl)
        r_mult = abs(tp - entry) / risk if risk else 0.0
        outcome = "OPEN"
        try:
            since = pd.Timestamp(r["candle_time"])
            if since.tzinfo is None:
                since = since.tz_localize("UTC")
            df, secs = _candles_df(r["instrument"], r["granularity"], start=since.strftime("%Y-%m-%d"))
            for ts, c in df.iterrows():
                if ts <= since or ts + pd.Timedelta(seconds=secs) > now:
                    continue  # skip the signal candle and any candle still forming
                hi, lo = float(c["High"]), float(c["Low"])
                hit_tp = hi >= tp if buy else lo <= tp
                hit_sl = lo <= sl if buy else hi >= sl
                if hit_sl:  # if both are touched in one candle, count the loss (conservative)
                    outcome = "LOSS"
                    break
                if hit_tp:
                    outcome = "WIN"
                    break
        except Exception:
            outcome = "?"
        if outcome == "WIN":
            wins += 1
            net_r += r_mult
        elif outcome == "LOSS":
            losses += 1
            net_r -= 1
        elif outcome == "OPEN":
            still_open += 1
        lines.append({
            "logged_at": r["logged_at"], "instrument": r["instrument"], "timeframe": r["granularity"],
            "signal": r["signal"], "entry": r["entry"], "sl": r["sl"], "tp": r["tp"], "outcome": outcome,
        })

    return {
        "total": len(rows), "wins": wins, "losses": losses, "open": still_open,
        "win_rate": (wins / (wins + losses) * 100) if (wins + losses) else None,
        "net_r": net_r, "rows": lines,
    }


def results_report():
    d = results_data()
    if d is None:
        print("No signals logged yet. Run 'scan H1' first.\n")
        return
    print(f"\nSignals logged: {d['total']}   Wins: {d['wins']}   Losses: {d['losses']}   Still open: {d['open']}")
    if d["win_rate"] is not None:
        print(f"Win rate (closed): {d['win_rate']:.0f}%   Net result: {d['net_r']:+.1f} R  (1 R = the risk on one trade)")
    print("Last signals:")
    for x in d["rows"][-15:]:
        print(f"  {x['logged_at']}  {x['instrument']:<9} {x['timeframe']:<3} {x['signal']:<4} -> {x['outcome']}")
    print("Note: ignores spread, so real results would be slightly worse.\n")


def run_tool(name, args):
    try:
        if name == "get_live_price":
            return get_live_price(**args)
        if name == "get_candles":
            return get_candles(**args)
        if name == "get_signal":
            return get_signal(**args)
        if name == "scan_market":
            return scan_market(args.get("granularity", "H1"), args.get("top_n") or 5)
        if name == "get_economic_calendar":
            return get_economic_calendar(**args)
        return {"error": "Unknown tool"}
    except Exception as e:  # report problems to Claude so it can tell the user
        return {"error": str(e)}


# ---------- Claude ----------

def call_claude(messages):
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": ANTHROPIC_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": MODEL,
            "max_tokens": 1500,
            "system": SYSTEM_PROMPT,
            "tools": TOOLS,
            "messages": messages,
        },
        timeout=90,
    )
    data = r.json()
    if r.status_code != 200:
        raise RuntimeError(data.get("error", {}).get("message", r.text))
    return data


def ask(history, question):
    """Answer one question. Tool calls stay local; history keeps only the plain Q&A."""
    messages = history[-20:] + [{"role": "user", "content": question}]
    for _ in range(6):
        data = call_claude(messages)
        if data["stop_reason"] != "tool_use":
            return "".join(b.get("text", "") for b in data["content"]).strip()
        messages.append({"role": "assistant", "content": data["content"]})
        results = []
        for block in data["content"]:
            if block["type"] == "tool_use":
                print(f"  [fetching {block['name']} ...]")
                result = run_tool(block["name"], block["input"])
                results.append(
                    {"type": "tool_result", "tool_use_id": block["id"], "content": json.dumps(result)}
                )
        messages.append({"role": "user", "content": results})
    return "I needed too many lookups for that. Try a more specific question."


# ---------- terminal ----------

def format_signal(s):
    head = f"{s['instrument']} ({s['granularity']}): "
    if s["signal"] == "NO TRADE":
        return head + "NO TRADE - " + s["reason"]
    return (
        head + f"{s['signal']}   [setup score {s['score']}/100]\n"
        f"    Entry {s['entry']}   SL {s['sl']} ({s['sl_distance']})   TP {s['tp']} ({s['tp_distance']})   R:R {s['rr']}\n"
        f"    Trend {s['trend']}, RSI {s['rsi']}   (candle {s['candle_time'][:16]})"
    )


def print_scan(res):
    sigs = res["signals"]
    print(f"\nScan {res['granularity']}: {res['scanned']} markets scanned, {len(sigs)} signals, "
          f"{res['no_trade_count']} with no trade.")
    if res["skipped_unavailable"]:
        print("No data for (skipped): " + ", ".join(res["skipped_unavailable"]))
    if not sigs:
        print("No signals right now. That is normal: waiting is part of trading.\n")
        return
    print(f"\n{'#':<3}{'Market':<11}{'Signal':<7}{'Score':<6}{'Entry':<11}{'Stop-loss':<11}{'Take-profit':<12}{'RSI'}")
    for i, s in enumerate(sigs, 1):
        print(f"{i:<3}{s['instrument']:<11}{s['signal']:<7}{s['score']:<6}{s['entry']:<11}{s['sl']:<11}{s['tp']:<12}{s['rsi']}")
    print()


def check_setup():
    if not ANTHROPIC_KEY:
        print("Missing environment variable: ANTHROPIC_API_KEY")
        sys.exit(1)
    try:
        p = get_live_price("EUR_USD")
        print(f"Market data connected (Yahoo Finance). EUR/USD last price: {p['price']}")
    except Exception as e:
        print("Could not get market data:", e)
        sys.exit(1)


HELP = """Commands:
  scan H1            scan the whole market on a timeframe (M15, H1, H4, D ...) and rank signals
  signal EURUSD H4   signal for one market (gold: XAU_USD, Dow: US30_USD)
  results            see how your logged signals turned out
  help / quit
Anything else is normal chat, e.g. "What's the best setup right now?" """


def main():
    check_setup()
    print("\nForex AI ready.")
    print(HELP)
    print("Educational only, not financial advice. Signals are rule-based and unproven: test on demo.\n")
    history = []
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        parts = q.split()
        cmd = parts[0].lower()
        try:
            if cmd in {"quit", "exit", "q"}:
                break
            elif cmd == "help":
                print(HELP + "\n")
            elif cmd == "results":
                results_report()
            elif cmd == "scan":
                gran = norm_gran(parts[1] if len(parts) > 1 else "H1")
                print(f"Scanning {len(WATCHLIST)} markets on {gran} ... (about a minute)")
                res = scan_market(gran)
                print_scan(res)
                if res["signals"]:
                    print("AI commentary on the top signals ...")
                    print("\nAI: " + ask([], (
                        "Here are the top rule-based signals from my market scan. Check this week's economic "
                        "calendar for the currencies involved. For each signal, give 2-3 lines: what the setup "
                        "is, any news risk, and the main thing that would invalidate it. Keep it short.\n"
                        + json.dumps(res["signals"][:3])
                    )) + "\n")
            elif cmd == "signal" and len(parts) >= 2:
                sig = get_signal(parts[1], parts[2] if len(parts) > 2 else "H1")
                print("\n" + format_signal(sig) + "\n")
                print("AI: " + ask([], (
                    "Here is a rule-based signal. Briefly explain it, check this week's economic calendar for "
                    "the currencies involved, and warn me about any news risk. Keep it short.\n" + json.dumps(sig)
                )) + "\n")
            else:
                answer = ask(history, q)
                print(f"\nAI: {answer}\n")
                history += [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]
        except Exception as e:
            print("Error:", e, "\n")


if __name__ == "__main__":
    main()
