"""
Forex AI Assistant (terminal version) with LIVE data from an OANDA demo account.

What it does:
  - live bid/ask prices
  - candles with indicators (SMA20, SMA50, RSI14, ATR14)
  - this week's economic calendar
  - RULE-BASED trade signals (BUY / SELL / NO TRADE) for the whole market:
    28 forex pairs, gold, silver, major indices and crypto (whatever your demo account offers)
  - Claude explains the signals and checks for news risk
  - every signal is logged to signals_log.csv so you can see how they did

It does NOT place trades. It only reads data (safe for a demo test).

Commands (anything else is normal chat):
  scan H1          scan the whole market on the H1 chart and rank the signals
  signal EURUSD H4 signal for one instrument
  results          check how logged signals turned out (win / loss / still open)
  help             show commands
  quit             exit

Setup:
  pip install requests
  Set three environment variables: ANTHROPIC_API_KEY, OANDA_API_KEY, OANDA_ACCOUNT_ID
Run:
  python forex_ai.py
"""

import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

MODEL = "claude-sonnet-5-5"
ANTHROPIC_KEY = os.environ.get("ANTHROPIC_API_KEY")
OANDA_KEY = os.environ.get("OANDA_API_KEY")
OANDA_ACCOUNT = os.environ.get("OANDA_ACCOUNT_ID")
OANDA_URL = "https://api-fxpractice.oanda.com"  # DEMO (practice) server

SIGNALS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "signals_log.csv")

GRANULARITIES = ["M1", "M5", "M15", "M30", "H1", "H4", "D", "W"]

# ---- Markets to scan. Edit this list freely (use OANDA names like EUR_USD). ----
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
    "BTC_USD", "ETH_USD",  # crypto (not offered on every OANDA account; skipped if missing)
]
WATCHLIST = FOREX_PAIRS + OTHER_MARKETS

VERSION = "2"
LAST_PRICE_ERROR = None  # the most recent reason a price request failed

NOT_FOREX = {"XAU", "XAG", "XPT", "XPD", "XCU", "BTC", "ETH", "LTC", "BCH"}

# ---- Signal rules (simple and fixed, so the same data always gives the same signal) ----
SL_ATR = 1.5   # stop-loss distance = 1.5 x ATR
TP_ATR = 3.0   # take-profit distance = 3.0 x ATR  (risk:reward 1:2)
MAX_SPREAD_FRACTION = 0.2  # skip if spread is more than 20% of the stop distance

SYSTEM_PROMPT = """You are a forex trading assistant. You help the user understand markets: technical analysis, fundamentals, economic news, risk management and position sizing.

Rules:
- Use the tools to get live prices, candles, signals and the economic calendar. Never invent prices, levels or news.
- Signals from get_signal and scan_market are RULE-BASED (trend from SMA20/SMA50, RSI filter, ATR stops). Present their levels exactly as given. You may explain them, point out risks, and check the calendar for news on the currencies involved, but do not change the levels unless the user asks.
- The signal score ranks how clean the trend setup is. It is NOT a probability of winning. Say so if asked.
- Be clear and concise. Explain your reasoning step by step.
- Never promise profits or guarantee outcomes. Always mention risk management (stop-loss, small risk per trade).
- You are not a financial advisor. This is educational analysis, and the user is testing on a demo account.
- You cannot place trades."""

TOOLS = [
    {
        "name": "get_live_price",
        "description": "Get the current live bid, ask and spread for an instrument from the OANDA demo feed.",
        "input_schema": {
            "type": "object",
            "properties": {
                "instrument": {"type": "string", "description": "Instrument like EUR_USD, USD_JPY, XAU_USD, US30_USD"}
            },
            "required": ["instrument"],
        },
    },
    {
        "name": "get_candles",
        "description": (
            "Get recent candles for an instrument plus computed indicators (SMA20, SMA50, RSI14, ATR14, "
            "period high/low). Use for trend and level analysis."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "instrument": {"type": "string", "description": "Instrument like EUR_USD"},
                "granularity": {"type": "string", "enum": GRANULARITIES, "description": "Candle size. Default H1."},
                "count": {"type": "integer", "description": "Number of candles (20 to 200). Default 100."},
            },
            "required": ["instrument"],
        },
    },
    {
        "name": "get_signal",
        "description": (
            "Get the rule-based trade signal (BUY, SELL or NO TRADE) for ONE instrument, with entry, "
            "stop-loss, take-profit and a setup score."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "instrument": {"type": "string", "description": "Instrument like EUR_USD or XAU_USD"},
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


def oanda_get(path, params=None):
    r = requests.get(
        OANDA_URL + path,
        headers={"Authorization": f"Bearer {OANDA_KEY}"},
        params=params,
        timeout=15,
    )
    if r.status_code != 200:
        try:
            msg = r.json().get("errorMessage", r.text)
        except Exception:
            msg = r.text
        raise RuntimeError(f"OANDA error {r.status_code}: {msg}")
    return r.json()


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


def fetch_ohlc(inst, gran, count):
    """Completed candles only, as parallel lists."""
    data = oanda_get(
        f"/v3/instruments/{inst}/candles",
        {"granularity": gran, "count": count, "price": "M"},
    )
    cs = [c for c in data["candles"] if c.get("complete")]
    return {
        "time": [c["time"] for c in cs],
        "o": [float(c["mid"]["o"]) for c in cs],
        "h": [float(c["mid"]["h"]) for c in cs],
        "l": [float(c["mid"]["l"]) for c in cs],
        "c": [float(c["mid"]["c"]) for c in cs],
    }


def get_prices(instruments):
    """Live prices for many instruments. Missing/unavailable ones are simply left out."""
    global LAST_PRICE_ERROR
    LAST_PRICE_ERROR = None
    out = {}
    for i in range(0, len(instruments), 20):
        chunk = instruments[i:i + 20]
        try:
            prices = oanda_get(f"/v3/accounts/{OANDA_ACCOUNT}/pricing", {"instruments": ",".join(chunk)})["prices"]
        except RuntimeError as e:
            LAST_PRICE_ERROR = str(e)
            prices = []  # one bad name can fail the batch, so retry one by one
            for inst in chunk:
                try:
                    prices += oanda_get(f"/v3/accounts/{OANDA_ACCOUNT}/pricing", {"instruments": inst})["prices"]
                except RuntimeError as e2:
                    LAST_PRICE_ERROR = str(e2)
        for p in prices:
            # When a market is closed OANDA may only give the closeout (last) prices.
            bid = p["bids"][0]["price"] if p.get("bids") else p.get("closeoutBid")
            ask = p["asks"][0]["price"] if p.get("asks") else p.get("closeoutAsk")
            if bid is None or ask is None:
                LAST_PRICE_ERROR = f"OANDA returned no bid/ask for {p.get('instrument')} (status: {p.get('status')})"
                continue
            out[p["instrument"]] = {
                "bid": float(bid),
                "ask": float(ask),
                "time": p.get("time"),
                "tradeable": p.get("tradeable", True),
            }
    return out


# ---------- tools ----------

def get_live_price(instrument):
    inst = norm_instrument(instrument)
    q = get_prices([inst]).get(inst)
    if not q:
        why = f" OANDA said: {LAST_PRICE_ERROR}" if LAST_PRICE_ERROR else " OANDA sent back an empty answer."
        return {"error": f"No price for {inst}. Check the name or whether your account offers it.{why}"}
    return {
        "instrument": inst,
        "bid": q["bid"],
        "ask": q["ask"],
        "spread": dist_text(inst, q["ask"] - q["bid"]),
        "time": q["time"],
        "tradeable": q["tradeable"],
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

def compute_signal(inst, gran="H1", quote=None):
    """Fixed rules. Same data in, same signal out.

    BUY : price > SMA20 > SMA50, SMA20 rising, RSI between 45 and 68
    SELL: price < SMA20 < SMA50, SMA20 falling, RSI between 32 and 55
    Stop = 1.5 x ATR, target = 3 x ATR (risk:reward 1:2). Skipped if the spread is too wide.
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

    if quote and quote.get("tradeable") is False:
        out["reason"] = "Market is closed right now"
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

    if quote:
        entry = quote["ask"] if side == "BUY" else quote["bid"]
        spread = quote["ask"] - quote["bid"]
    else:
        entry, spread = cl[-1], 0.0
    sl_d, tp_d = SL_ATR * a, TP_ATR * a
    if spread > MAX_SPREAD_FRACTION * sl_d:
        out["reason"] = "Spread is too wide compared with the stop distance"
        return out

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
    """Save BUY/SELL signals to the CSV (one row per instrument/timeframe/candle)."""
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
    inst = norm_instrument(instrument)
    sig = compute_signal(inst, granularity, get_prices([inst]).get(inst))
    log_signals([sig])
    return sig


def scan_market(granularity="H1", top_n=None):
    gran = norm_gran(granularity)
    prices = get_prices(WATCHLIST)
    if not prices:
        raise RuntimeError("Could not get any prices from OANDA. " + (LAST_PRICE_ERROR or ""))
    skipped = [i for i in WATCHLIST if i not in prices]
    todo = [i for i in WATCHLIST if i in prices]

    def work(inst):
        try:
            return compute_signal(inst, gran, prices[inst])
        except Exception as e:
            return {"instrument": inst, "error": str(e)}

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(work, todo))

    skipped += [r["instrument"] for r in results if "error" in r]
    good = [r for r in results if "error" not in r]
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
    for r in rows:
        entry, sl, tp = float(r["entry"]), float(r["sl"]), float(r["tp"])
        buy = r["signal"] == "BUY"
        risk = abs(entry - sl)
        r_mult = abs(tp - entry) / risk if risk else 0.0
        outcome = "OPEN"
        try:
            data = oanda_get(
                f"/v3/instruments/{r['instrument']}/candles",
                {"granularity": r["granularity"], "from": r["candle_time"], "count": 500, "price": "M"},
            )
            for c in data["candles"]:
                if c["time"] <= r["candle_time"] or not c.get("complete"):
                    continue
                hi, lo = float(c["mid"]["h"]), float(c["mid"]["l"])
                hit_tp = hi >= tp if buy else lo <= tp
                hit_sl = lo <= sl if buy else hi >= sl
                if hit_sl:  # if both are touched in one candle, count the loss (conservative)
                    outcome = "LOSS"
                    break
                if hit_tp:
                    outcome = "WIN"
                    break
        except RuntimeError:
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
    print("Note: uses mid prices and ignores spread, so real results would be slightly worse.\n")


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
        print("Not available on your account (skipped): " + ", ".join(res["skipped_unavailable"]))
    if not sigs:
        print("No signals right now. That is normal: waiting is part of trading.\n")
        return
    print(f"\n{'#':<3}{'Market':<11}{'Signal':<7}{'Score':<6}{'Entry':<11}{'Stop-loss':<11}{'Take-profit':<12}{'RSI'}")
    for i, s in enumerate(sigs, 1):
        print(f"{i:<3}{s['instrument']:<11}{s['signal']:<7}{s['score']:<6}{s['entry']:<11}{s['sl']:<11}{s['tp']:<12}{s['rsi']}")
    print()


def check_setup():
    missing = [
        n
        for n, v in [
            ("ANTHROPIC_API_KEY", ANTHROPIC_KEY),
            ("OANDA_API_KEY", OANDA_KEY),
            ("OANDA_ACCOUNT_ID", OANDA_ACCOUNT),
        ]
        if not v
    ]
    if missing:
        print("Missing environment variables: " + ", ".join(missing))
        print("Set them first, then run again. See the setup steps.")
        sys.exit(1)
    try:
        p = get_live_price("EUR_USD")
        if "error" in p:
            raise RuntimeError(p["error"])
        print(f"OANDA demo connected. EUR/USD live: bid {p['bid']} / ask {p['ask']}")
    except Exception as e:
        print("Could not connect to OANDA:", e)
        print("Check OANDA_API_KEY and OANDA_ACCOUNT_ID (use your DEMO/practice details).")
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
                    top = res["signals"][:3]
                    print("AI commentary on the top signals ...")
                    print("\nAI: " + ask([], (
                        "Here are the top rule-based signals from my market scan. Check this week's economic "
                        "calendar for the currencies involved. For each signal, give 2-3 lines: what the setup "
                        "is, any news risk, and the main thing that would invalidate it. Keep it short.\n"
                        + json.dumps(top)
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
