import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import feedparser

from datetime import datetime
from zoneinfo import ZoneInfo

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    st_autorefresh = None


# ============================================================
# LOPEZ FX AI PRO — MULTI-STRATEGY + SMC/ICT ENHANCED
# Experimental market analysis only. No trade execution.
# ============================================================

st.set_page_config(
    page_title="LOPEZ FX AI PRO",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

TZ = ZoneInfo("Africa/Nairobi")

MARKETS = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "USDCHF": "CHF=X",
    "AUDUSD": "AUDUSD=X",
    "NZDUSD": "NZDUSD=X",
    "USDCAD": "CAD=X",
    "EURJPY": "EURJPY=X",
    "GBPJPY": "GBPJPY=X",
    "EURGBP": "EURGBP=X",
    "AUDJPY": "AUDJPY=X",
    "GBPCAD": "GBPCAD=X",
    "EURCAD": "EURCAD=X",
    "XAUUSD": "GC=F",  # Gold futures proxy, not spot XAUUSD.
}

NEWS_FEEDS = [
    "https://www.myfxbook.com/rss/latest-forex-news",
]

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    .main-title {font-size: 2rem; font-weight: 800; letter-spacing: .02em;}
    .subtle {color: #8b949e; font-size: .9rem;}
    div[data-testid="stMetric"] {
        background: rgba(128,128,128,.08);
        border: 1px solid rgba(128,128,128,.16);
        padding: 12px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">📈 LOPEZ FX AI PRO</div>', unsafe_allow_html=True)
st.caption("Multi-strategy market analysis • SMC/ICT enhancement • H4 / H1 / M15 / M5")

st.warning(
    "Experimental analysis only — not financial advice and not a proven trading system. "
    "Strategy scores are not win probabilities. Market data may be delayed or unavailable. "
    "XAUUSD is represented by gold futures (GC=F), not spot gold. No trades are executed."
)


# ============================================================
# SETTINGS
# ============================================================

st.sidebar.header("⚙️ Settings")
broker = st.sidebar.selectbox(
    "Broker account",
    ["FBS Standard USD", "FXPesa Standard USD"],
)
auto_scan = st.sidebar.checkbox("Automatic scan every 5 minutes", value=True)
if auto_scan and st_autorefresh is not None:
    refresh_count = st_autorefresh(interval=300000, key="lopez_refresh")
else:
    refresh_count = -1
    if auto_scan and st_autorefresh is None:
        st.sidebar.info("Install streamlit-autorefresh to enable automatic refresh.")

st.sidebar.divider()
st.sidebar.write("H4 — Major direction")
st.sidebar.write("H1 — Structure")
st.sidebar.write("M15 — Main setup")
st.sidebar.write("M5 — Entry timing")
st.sidebar.caption("Scanning and refresh run only while this app is open.")
st.sidebar.caption(f"Selected account: {broker}")


# ============================================================
# DATA + INDICATORS
# ============================================================

@st.cache_data(ttl=240, show_spinner=False)
def get_data(ticker, interval, period):
    try:
        frame = yf.download(
            ticker,
            interval=interval,
            period=period,
            progress=False,
            auto_adjust=True,
            threads=False,
        )
        if frame is None or frame.empty:
            return pd.DataFrame()

        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)

        needed = ["Open", "High", "Low", "Close"]
        if not all(column in frame.columns for column in needed):
            return pd.DataFrame()

        frame = frame[needed].copy()
        for column in needed:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.dropna()
        frame = frame[~frame.index.duplicated(keep="last")]
        return frame.sort_index()
    except Exception:
        return pd.DataFrame()


def add_indicators(frame):
    if frame is None or frame.empty or len(frame) < 55:
        return pd.DataFrame()

    d = frame.copy()
    d["EMA20"] = d["Close"].ewm(span=20, adjust=False).mean()
    d["EMA50"] = d["Close"].ewm(span=50, adjust=False).mean()

    delta = d["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))

    previous_close = d["Close"].shift(1)
    true_range = pd.concat(
        [
            d["High"] - d["Low"],
            (d["High"] - previous_close).abs(),
            (d["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["ATR"] = true_range.ewm(alpha=1 / 14, adjust=False).mean()

    d["RESISTANCE"] = d["High"].rolling(20).max().shift(1)
    d["SUPPORT"] = d["Low"].rolling(20).min().shift(1)
    return d.replace([np.inf, -np.inf], np.nan).dropna()


@st.cache_data(ttl=240, show_spinner=False)
def get_market_data(symbol):
    ticker = MARKETS[symbol]
    m5_raw = get_data(ticker, "5m", "5d")
    m15_raw = get_data(ticker, "15m", "60d")
    h1_raw = get_data(ticker, "1h", "730d")
    daily = get_data(ticker, "1d", "2y")

    if h1_raw.empty:
        h4_raw = pd.DataFrame()
    else:
        h4_raw = h1_raw.resample("4h").agg(
            {
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
            }
        ).dropna()

    return {
        "M5": add_indicators(m5_raw),
        "M15": add_indicators(m15_raw),
        "H1": add_indicators(h1_raw),
        "H4": add_indicators(h4_raw),
        "D1": daily,
    }


def trend_direction(frame):
    if frame is None or frame.empty or len(frame) < 55:
        return 0
    last = frame.iloc[-1]
    if last["EMA20"] > last["EMA50"] and last["Close"] > last["EMA20"]:
        return 1
    if last["EMA20"] < last["EMA50"] and last["Close"] < last["EMA20"]:
        return -1
    return 0


def safe_number(value):
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


# ============================================================
# SMC / ICT — SUPPORTING EVIDENCE, NOT MANDATORY GATES
# ============================================================

def smc_analysis(frame):
    result = {
        "structure": "Unclear",
        "bos": "None",
        "choch": "None",
        "sweep": "None",
        "liquidity_high": None,
        "liquidity_low": None,
        "ob": None,
        "fvg": None,
        "displacement": "Not identified",
        "zone": "Unclear",
        "bull": 0.0,
        "bear": 0.0,
    }

    if frame is None or frame.empty or len(frame) < 55:
        return result

    last = frame.iloc[-1]
    prior = frame.iloc[-21:-1]
    previous_structure = frame.iloc[-41:-21]

    old_high = float(prior["High"].max())
    old_low = float(prior["Low"].min())
    older_high = float(previous_structure["High"].max())
    older_low = float(previous_structure["Low"].min())

    result["liquidity_high"] = old_high
    result["liquidity_low"] = old_low

    # Break of a recent range is treated as a simple BOS candidate.
    if last["Close"] > old_high:
        result["structure"] = "Bullish"
        result["bos"] = "Bullish BOS candidate"
        result["bull"] += 0.7
        if last["Close"] < older_high:
            result["choch"] = "Possible bullish CHOCH"
            result["bull"] += 0.2
    elif last["Close"] < old_low:
        result["structure"] = "Bearish"
        result["bos"] = "Bearish BOS candidate"
        result["bear"] += 0.7
        if last["Close"] > older_low:
            result["choch"] = "Possible bearish CHOCH"
            result["bear"] += 0.2
    elif last["EMA20"] > last["EMA50"]:
        result["structure"] = "Bullish"
    elif last["EMA20"] < last["EMA50"]:
        result["structure"] = "Bearish"

    # Liquidity sweeps are optional evidence; no sweep is required for a signal.
    if last["Low"] < old_low and last["Close"] > old_low:
        result["sweep"] = "Possible sell-side liquidity sweep"
        result["bull"] += 0.5
    elif last["High"] > old_high and last["Close"] < old_high:
        result["sweep"] = "Possible buy-side liquidity sweep"
        result["bear"] += 0.5

    # Premium / discount based on the recent dealing range.
    range_high = float(frame["High"].iloc[-50:].max())
    range_low = float(frame["Low"].iloc[-50:].min())
    midpoint = (range_high + range_low) / 2
    if last["Close"] < midpoint:
        result["zone"] = "Discount"
    elif last["Close"] > midpoint:
        result["zone"] = "Premium"
    else:
        result["zone"] = "Equilibrium"

    # Displacement candidate: large body compared with recent ATR.
    body = abs(float(last["Close"] - last["Open"]))
    recent_atr = float(frame["ATR"].iloc[-20:].median())
    if recent_atr > 0 and body >= recent_atr * 1.2:
        if last["Close"] > last["Open"]:
            result["displacement"] = "Bullish displacement candidate"
            result["bull"] += 0.3
        elif last["Close"] < last["Open"]:
            result["displacement"] = "Bearish displacement candidate"
            result["bear"] += 0.3

    # Simplified opposing-candle order-block candidate.
    recent = frame.iloc[-25:-1]
    if result["structure"] == "Bullish":
        opposing = recent[recent["Close"] < recent["Open"]]
        if not opposing.empty:
            candle = opposing.iloc[-1]
            result["ob"] = (
                float(candle["Low"]),
                float(candle["High"]),
                "Bullish OB candidate",
            )
            result["bull"] += 0.3
    elif result["structure"] == "Bearish":
        opposing = recent[recent["Close"] > recent["Open"]]
        if not opposing.empty:
            candle = opposing.iloc[-1]
            result["ob"] = (
                float(candle["Low"]),
                float(candle["High"]),
                "Bearish OB candidate",
            )
            result["bear"] += 0.3

    # Three-candle FVG candidate.
    for i in range(len(frame) - 1, max(2, len(frame) - 26), -1):
        first = frame.iloc[i - 2]
        third = frame.iloc[i]
        if first["High"] < third["Low"]:
            result["fvg"] = (
                float(first["High"]),
                float(third["Low"]),
                "Bullish FVG candidate",
            )
            result["bull"] += 0.2
            break
        if first["Low"] > third["High"]:
            result["fvg"] = (
                float(third["High"]),
                float(first["Low"]),
                "Bearish FVG candidate",
            )
            result["bear"] += 0.2
            break

    return result


# ============================================================
# TARGET CONTEXT
# ============================================================

def assess_target(direction, entry, target, h1):
    if h1 is None or h1.empty or target is None:
        return "Not enough data to assess"

    recent = h1.iloc[-100:]
    if direction == "BUY":
        levels = recent["High"]
        levels = levels[(levels > entry) & (levels < target)]
    else:
        levels = recent["Low"]
        levels = levels[(levels < entry) & (levels > target)]

    if levels.empty:
        return "No historical obstacle identified"

    nearest = float(levels.min() if direction == "BUY" else levels.max())
    distance = abs(nearest - entry)
    required = abs(target - entry)

    if required > 0 and distance < required * 0.5:
        return f"Challenging — historical level near {nearest:.5f}"
    return f"Possible — historical level near {nearest:.5f}"


def analyse_market(symbol):
    data = get_market_data(symbol)
    for timeframe in ["M5", "M15", "H1", "H4"]:
        if data[timeframe].empty:
            return None

    m5, m15, h1, h4 = data["M5"], data["M15"], data["H1"], data["H4"]
    last = m15.iloc[-1]

    entry = float(last["Close"])
    atr = float(last["ATR"])
    rsi = float(last["RSI"])
    score = 0.0
    reasons = []

    h4_score = trend_direction(h4)
    h1_score = trend_direction(h1)
    m15_score = trend_direction(m15)

    for label, value, points in [
        ("H4", h4_score, 1.0),
        ("H1", h1_score, 1.0),
        ("M15", m15_score, 1.0),
    ]:
        score += value * points
        if value > 0:
            reasons.append(f"{label} bullish trend")
        elif value < 0:
            reasons.append(f"{label} bearish trend")

    if 52 <= rsi <= 70:
        score += 0.7
        reasons.append("Bullish RSI momentum")
    elif 30 <= rsi <= 48:
        score -= 0.7
        reasons.append("Bearish RSI momentum")

    resistance = safe_number(last["RESISTANCE"])
    support = safe_number(last["SUPPORT"])

    if resistance is not None and entry > resistance:
        score += 1.0
        reasons.append("Resistance breakout")
    elif support is not None and entry < support:
        score -= 1.0
        reasons.append("Support breakdown")

    if (
        last["Close"] > last["EMA50"]
        and last["Low"] <= last["EMA20"]
        and last["Close"] > last["EMA20"]
    ):
        score += 0.7
        reasons.append("Bullish trend pullback")
    elif (
        last["Close"] < last["EMA50"]
        and last["High"] >= last["EMA20"]
        and last["Close"] < last["EMA20"]
    ):
        score -= 0.7
        reasons.append("Bearish trend pullback")

    if support is not None and abs(entry - support) <= atr * 0.4:
        score += 0.3
        reasons.append("Near support")
    if resistance is not None and abs(entry - resistance) <= atr * 0.4:
        score -= 0.3
        reasons.append("Near resistance")

    smc = smc_analysis(m15)
    score += smc["bull"] - smc["bear"]
    for key in ["bos", "choch", "sweep", "displacement"]:
        if smc[key] != "None" and smc[key] != "Not identified":
            reasons.append(smc[key])

    m5_score = trend_direction(m5)
    m5_timing = "Bullish" if m5_score > 0 else "Bearish" if m5_score < 0 else "Mixed"

    if score >= 2.5:
        bias, signal = "Bullish", "BUY"
    elif score <= -2.5:
        bias, signal = "Bearish", "SELL"
    else:
        bias, signal = "Neutral", "WAIT"

    warnings = []
    if signal == "BUY" and m5_score < 0:
        warnings.append("M5 timing currently opposes BUY.")
    if signal == "SELL" and m5_score > 0:
        warnings.append("M5 timing currently opposes SELL.")
    if h4_score and h1_score and h4_score != h1_score:
        warnings.append("H4 and H1 directions disagree.")
    if atr <= 0:
        warnings.append("ATR is unavailable or invalid.")

    stop = risk = tp1 = tp2 = tp3 = None
    if signal == "BUY":
        swing_low = float(m15["Low"].iloc[-20:].min())
        stop = min(swing_low, entry - atr * 1.2)
        risk = entry - stop
        if risk <= 0:
            signal, bias = "WAIT", "Neutral"
            stop = risk = None
        else:
            tp1, tp2, tp3 = entry + risk * 2, entry + risk * 3, entry + risk * 4
    elif signal == "SELL":
        swing_high = float(m15["High"].iloc[-20:].max())
        stop = max(swing_high, entry + atr * 1.2)
        risk = stop - entry
        if risk <= 0:
            signal, bias = "WAIT", "Neutral"
            stop = risk = None
        else:
            tp1, tp2, tp3 = entry - risk * 2, entry - risk * 3, entry - risk * 4

    target_status = {}
    if signal in ["BUY", "SELL"]:
        target_status = {
            "TP1": assess_target(signal, entry, tp1, h1),
            "TP2": assess_target(signal, entry, tp2, h1),
            "TP3": assess_target(signal, entry, tp3, h1),
        }

    # Nearby historical liquidity objective, not a forecast.
    objective = None
    if signal == "BUY":
        highs = h1["High"].iloc[-100:]
        candidates = highs[highs > entry]
        objective = float(candidates.min()) if not candidates.empty else None
    elif signal == "SELL":
        lows = h1["Low"].iloc[-100:]
        candidates = lows[lows < entry]
        objective = float(candidates.max()) if not candidates.empty else None

    return {
        "market": symbol,
        "signal": signal,
        "bias": bias,
        "score": round(float(score), 2),
        "entry": entry,
        "sl": stop,
        "risk_distance": risk,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp3,
        "rsi": rsi,
        "atr": atr,
        "m5_timing": m5_timing,
        "reasons": reasons,
        "warnings": warnings,
        "structure": smc["structure"],
        "bos": smc["bos"],
        "choch": smc["choch"],
        "sweep": smc["sweep"],
        "liquidity_high": smc["liquidity_high"],
        "liquidity_low": smc["liquidity_low"],
        "ob": smc["ob"],
        "fvg": smc["fvg"],
        "displacement": smc["displacement"],
        "zone": smc["zone"],
        "objective": objective,
        "target_status": target_status,
        "data": data,
    }


# ============================================================
# NEWS
# ============================================================

@st.cache_data(ttl=600, show_spinner=False)
def get_news():
    articles = []
    for url in NEWS_FEEDS:
        try:
            feed = feedparser.parse(url)
            for item in feed.entries[:20]:
                articles.append(
                    {
                        "title": item.get("title", "No title"),
                        "published": item.get("published", "Date unavailable"),
                        "link": item.get("link", ""),
                    }
                )
        except Exception:
            continue
    return articles[:20]


# ============================================================
# DAILY HISTORY
# ============================================================

def save_history(results):
    filename = "lopez_daily_history.csv"
    now = datetime.now(TZ)
    rows = [
        {
            "Date": now.strftime("%Y-%m-%d"),
            "Time": now.strftime("%H:%M:%S"),
            "Market": item["market"],
            "Bias": item["bias"],
            "Signal": item["signal"],
            "Score": item["score"],
            "Entry": item["entry"],
        }
        for item in results
    ]
    if not rows:
        return
    new = pd.DataFrame(rows)
    try:
        old = pd.read_csv(filename)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        old = pd.DataFrame()
    combined = pd.concat([old, new], ignore_index=True)
    # Keep the latest observation for each market per calendar day, matching
    # the original daily-summary behavior.
    combined = combined.drop_duplicates(subset=["Date", "Market"], keep="last")
    combined.to_csv(filename, index=False)


# ============================================================
# SCANNER + SESSION STATE
# ============================================================

def run_full_scan():
    results = []
    progress = st.progress(0)
    status = st.empty()
    for index, symbol in enumerate(MARKETS):
        status.write(f"Analysing {symbol}...")
        try:
            result = analyse_market(symbol)
            if result is not None:
                results.append(result)
        except Exception as exc:
            st.warning(f"{symbol}: analysis could not be completed ({exc}).")
        progress.progress((index + 1) / len(MARKETS))
    progress.empty()
    status.empty()
    save_history(results)
    return results


if "results" not in st.session_state:
    st.session_state.results = []
if "last_scan_refresh" not in st.session_state:
    st.session_state.last_scan_refresh = None

manual_scan = st.button("🔎 SCAN ALL 14 MARKETS", use_container_width=True)
should_scan = manual_scan
if auto_scan and refresh_count != st.session_state.last_scan_refresh:
    should_scan = True

if should_scan:
    with st.spinner("LOPEZ FX AI PRO is analysing the markets..."):
        st.session_state.results = run_full_scan()
        st.session_state.last_scan_refresh = refresh_count
    st.success("Market scan completed.")

results = st.session_state.results


# ============================================================
# MAIN TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs(
    ["💬 AI CHAT", "📊 TRADING TERMINAL", "📰 NEWS CENTRE", "📅 DAILY HISTORY"]
)


# ============================================================
# CHAT — RULE-BASED EDUCATIONAL HELPER
# ============================================================

with tab1:
    st.subheader("Chat with LOPEZ FX AI")
    st.caption("Educational rule-based helper; it is not a connected language model.")
    question = st.text_input("Ask about forex, SMC/ICT or risk management", key="chat_question")
    if st.button("Ask LOPEZ", key="ask_lopez"):
        q = question.lower().strip()
        if not q:
            st.info("Type a question first.")
        elif "liquidity" in q:
            st.write(
                "Potential liquidity areas include equal highs, equal lows, "
                "recent swing highs/lows and previous session highs/lows. "
                "They are possible areas of interest, not guaranteed price targets."
            )
        elif "order block" in q or q == "ob":
            st.write(
                "An order-block candidate is often the last opposing candle "
                "before a strong move. This app uses simplified candle rules; "
                "the zone needs independent confirmation."
            )
        elif "fvg" in q or "fair value gap" in q:
            st.write(
                "A Fair Value Gap is commonly described as a three-candle "
                "imbalance. Price may revisit it, but a revisit is not guaranteed."
            )
        elif "choch" in q:
            st.write(
                "CHOCH means a possible change in the prior market structure. "
                "This app labels only a simplified candidate, not a confirmed institutional signal."
            )
        elif "risk" in q or "lot" in q or "position size" in q:
            st.write(
                "Position size depends on account equity, chosen risk amount, "
                "stop distance and the broker's verified contract/tick specifications. "
                "This version does not calculate broker-accurate lot sizes."
            )
        elif "score" in q or "confidence" in q:
            st.write(
                "The strategy score measures the direction and amount of rule-based "
                "evidence. It is not a win probability or a guarantee."
            )
        else:
            st.write(
                "I can explain RSI, EMA, support/resistance, trend pullbacks, "
                "breakouts, liquidity, BOS/CHOCH, order blocks, FVGs and risk concepts. "
                "This chat is rule-based, not a connected AI model."
            )


# ============================================================
# TRADING TERMINAL — MARKET SELECTOR IS ON THE MAIN SCREEN
# ============================================================

with tab2:
    st.subheader("Professional Trading Terminal")
    selected_market = st.selectbox(
        "📊 Select market",
        list(MARKETS.keys()),
        key="terminal_market_selector",
    )

    if results:
        selected = next((r for r in results if r["market"] == selected_market), None)

        if selected is None:
            st.warning(
                f"No completed scan result for {selected_market}. "
                "Run the 14-market scan again."
            )
        else:
            if selected["signal"] == "BUY":
                st.success("🟢 BUY — rule-based bullish setup")
            elif selected["signal"] == "SELL":
                st.error("🔴 SELL — rule-based bearish setup")
            else:
                st.warning("🟡 WAIT — no sufficiently strong directional setup")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Market bias", selected["bias"])
            c2.metric("Strategy score", selected["score"])
            c3.metric("RSI", f'{selected["rsi"]:.1f}')
            c4.metric("M5 timing", selected["m5_timing"])

            st.caption(
                f"Latest analysed M15 close: {selected['entry']:.5f} | "
                f"ATR: {selected['atr']:.5f}"
            )

            left, right = st.columns(2)
            with left:
                st.markdown("**Market structure**")
                st.write(f"Structure: {selected['structure']}")
                st.write(f"BOS: {selected['bos']}")
                st.write(f"CHOCH: {selected['choch']}")
                st.write(f"Premium / Discount: {selected['zone']}")
            with right:
                st.markdown("**Liquidity and imbalance**")
                high = selected["liquidity_high"]
                low = selected["liquidity_low"]
                st.write(f"Buy-side liquidity reference: {high:.5f}" if high is not None else "Buy-side liquidity: unavailable")
                st.write(f"Sell-side liquidity reference: {low:.5f}" if low is not None else "Sell-side liquidity: unavailable")
                st.write(f"Sweep: {selected['sweep']}")
                st.write(f"Displacement: {selected['displacement']}")

            if selected["objective"] is not None:
                st.info(
                    f"Potential historical objective: {selected['objective']:.5f}. "
                    "This is a nearby historical level, not a prediction."
                )
            else:
                st.info("No clear nearby historical objective identified.")

            if selected["ob"]:
                low_ob, high_ob, label_ob = selected["ob"]
                st.write(f"**Order block candidate:** {label_ob} ({low_ob:.5f} – {high_ob:.5f})")
            else:
                st.write("**Order block candidate:** Not identified")

            if selected["fvg"]:
                low_fvg, high_fvg, label_fvg = selected["fvg"]
                st.write(f"**FVG candidate:** {label_fvg} ({low_fvg:.5f} – {high_fvg:.5f})")
            else:
                st.write("**FVG candidate:** Not identified")

            st.divider()
            if selected["signal"] in ["BUY", "SELL"] and selected["sl"] is not None:
                st.subheader("Trade plan — theoretical levels")
                p1, p2, p3 = st.columns(3)
                p1.metric("Entry", f'{selected["entry"]:.5f}')
                p2.metric("Stop loss", f'{selected["sl"]:.5f}')
                p3.metric("Risk distance", f'{selected["risk_distance"]:.5f}')

                t1, t2, t3 = st.columns(3)
                t1.metric("TP1 — 1:2", f'{selected["tp1"]:.5f}')
                t2.metric("TP2 — 1:3", f'{selected["tp2"]:.5f}')
                t3.metric("TP3 — 1:4", f'{selected["tp3"]:.5f}')

                st.markdown("**Historical target obstacles**")
                for key in ["TP1", "TP2", "TP3"]:
                    st.write(f"{key}: {selected['target_status'].get(key, 'Not assessed')}")
                st.caption(
                    "Targets are arithmetic risk/reward levels. The app does not know "
                    "whether price will reach them. Check spread, slippage and news risk."
                )
            else:
                st.info(
                    "No trade plan is shown because the combined strategy score "
                    "does not currently meet the signal threshold."
                )

            if selected["warnings"]:
                st.subheader("Warnings")
                for warning in selected["warnings"]:
                    st.warning(warning)

            st.subheader("Why this analysis?")
            if selected["reasons"]:
                for reason in selected["reasons"]:
                    st.write(f"• {reason}")
            else:
                st.write("No strong strategy evidence identified.")

            st.subheader("M15 price chart")
            st.line_chart(selected["data"]["M15"]["Close"])

    else:
        st.info("Press SCAN ALL 14 MARKETS above to load individual market analysis.")

    st.divider()
    st.subheader("All 14 Markets")
    if results:
        table = [
            {
                "Market": r["market"],
                "Bias": r["bias"],
                "Signal": r["signal"],
                "Score": r["score"],
                "RSI": round(r["rsi"], 1),
                "M5 timing": r["m5_timing"],
                "Entry": round(r["entry"], 5),
            }
            for r in results
        ]
        st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)
    else:
        st.caption("The scanner table will appear after a successful scan.")


# ============================================================
# NEWS CENTRE
# ============================================================

with tab3:
    st.subheader("Economic News Centre")
    news = get_news()
    if news:
        st.write(f"{len(news)} articles available")
        for item in news:
            st.markdown(f"**{item['title']}**")
            st.caption(item["published"])
            if item["link"]:
                st.markdown(f"[Read article]({item['link']})")
            st.divider()
    else:
        st.warning("News feed unavailable. Try refreshing later.")
    st.caption("Headlines are supplied by an RSS feed; this is not a full economic calendar or impact forecast.")


# ============================================================
# DAILY HISTORY
# ============================================================

with tab4:
    st.subheader("Daily Market History")
    try:
        history = pd.read_csv("lopez_daily_history.csv")
        if history.empty:
            st.info("No daily history available yet.")
        else:
            st.dataframe(history, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download history",
                history.to_csv(index=False),
                file_name="lopez_daily_history.csv",
                mime="text/csv",
            )
    except (FileNotFoundError, pd.errors.EmptyDataError):
        st.info("No daily history available yet.")
    st.caption(
        "The CSV is stored in the app's local environment. Streamlit Cloud "
        "may reset local files during restarts or redeployments."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.caption(
    f"LOPEZ FX AI PRO | {broker} | Kenya time: "
    f"{datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S')}"
)
st.caption(
    "Experimental analysis only. Strategy scores are not win probabilities. "
    "No automatic trade execution. Verify every level independently."
)
