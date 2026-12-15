import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import feedparser

from datetime import datetime
from zoneinfo import ZoneInfo
from streamlit_autorefresh import st_autorefresh

# ======================================================
# LOPEZ FX AI PRO — MULTI-STRATEGY + SMC/ICT
# Experimental analysis only. No trade execution.
# ======================================================

st.set_page_config(
    page_title="LOPEZ FX AI PRO",
    page_icon="📈",
    layout="wide"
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
    "XAUUSD": "GC=F"
}

NEWS_FEEDS = [
    "https://www.myfxbook.com/rss/latest-forex-news"
]

st.title("📈 LOPEZ FX AI PRO")
st.caption(
    "Multi-strategy analysis | SMC/ICT enhancement | "
    "H4 • H1 • M15 • M5"
)

st.warning(
    "Experimental analysis only. Strategy scores are not "
    "win probabilities. Yahoo Finance data may be delayed. "
    "XAUUSD uses gold futures (GC=F) as a proxy."
)

# ======================================================
# SETTINGS
# ======================================================

st.sidebar.header("⚙️ Settings")

broker = st.sidebar.selectbox(
    "Broker account",
    ["FBS Standard USD", "FXPesa Standard USD"]
)

selected_market = st.sidebar.selectbox(
    "Select market",
    list(MARKETS.keys())
)

auto_scan = st.sidebar.checkbox(
    "Automatic scan every 5 minutes",
    value=True
)

if auto_scan:
    refresh_count = st_autorefresh(
        interval=300000,
        key="lopez_refresh"
    )
else:
    refresh_count = -1

st.sidebar.divider()
st.sidebar.write("H4 — Major direction")
st.sidebar.write("H1 — Structure")
st.sidebar.write("M15 — Main setup")
st.sidebar.write("M5 — Entry timing")

st.sidebar.caption(
    "Scanning runs only while this app is open."
)

# ======================================================
# DATA
# ======================================================

@st.cache_data(ttl=240, show_spinner=False)
def get_data(ticker, interval, period):

    try:
        df = yf.download(
            ticker,
            interval=interval,
            period=period,
            progress=False,
            auto_adjust=True,
            threads=False
        )

        if df is None or df.empty:
            return pd.DataFrame()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        required = ["Open", "High", "Low", "Close"]

        if not all(c in df.columns for c in required):
            return pd.DataFrame()

        df = df[required].copy()

        for col in required:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        return df.dropna()

    except Exception:
        return pd.DataFrame()


def add_indicators(df):

    if df.empty or len(df) < 55:
        return pd.DataFrame()

    d = df.copy()

    d["EMA20"] = d["Close"].ewm(
        span=20, adjust=False
    ).mean()

    d["EMA50"] = d["Close"].ewm(
        span=50, adjust=False
    ).mean()

    delta = d["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    d["RSI"] = 100 - (100 / (1 + rs))

    previous_close = d["Close"].shift(1)

    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - previous_close).abs(),
        (d["Low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    d["ATR"] = tr.ewm(
        alpha=1/14, adjust=False
    ).mean()

    d["RESISTANCE"] = (
        d["High"].rolling(20).max().shift(1)
    )

    d["SUPPORT"] = (
        d["Low"].rolling(20).min().shift(1)
    )

    return d.dropna()


def get_market_data(symbol):

    ticker = MARKETS[symbol]

    m5 = get_data(ticker, "5m", "5d")
    m15 = get_data(ticker, "15m", "60d")
    h1 = get_data(ticker, "1h", "730d")
    daily = get_data(ticker, "1d", "2y")

    if h1.empty:
        h4 = pd.DataFrame()
    else:
        h4 = h1.resample("4h").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last"
        }).dropna()

    return {
        "M5": add_indicators(m5),
        "M15": add_indicators(m15),
        "H1": add_indicators(h1),
        "H4": add_indicators(h4),
        "D1": daily
    }


# ======================================================
# MULTI-TIMEFRAME TREND
# ======================================================

def trend_direction(df):

    if df.empty or len(df) < 55:
        return 0

    last = df.iloc[-1]

    if (
        last["EMA20"] > last["EMA50"]
        and last["Close"] > last["EMA20"]
    ):
        return 1

    if (
        last["EMA20"] < last["EMA50"]
        and last["Close"] < last["EMA20"]
    ):
        return -1

    return 0


# ======================================================
# SMC / ICT ANALYSIS
# ======================================================

def smc_analysis(df):

    result = {
        "structure": "Unclear",
        "bos": "None",
        "sweep": "None",
        "liquidity_high": None,
        "liquidity_low": None,
        "ob": None,
        "fvg": None,
        "zone": "Unclear",
        "bull": 0.0,
        "bear": 0.0
    }

    if df.empty or len(df) < 30:
        return result

    last = df.iloc[-1]

    prior = df.iloc[-21:-1]

    old_high = float(prior["High"].max())
    old_low = float(prior["Low"].min())

    result["liquidity_high"] = old_high
    result["liquidity_low"] = old_low

    # Break of structure

    if last["Close"] > old_high:
        result["structure"] = "Bullish"
        result["bos"] = "Bullish BOS"
        result["bull"] += 0.7

    elif last["Close"] < old_low:
        result["structure"] = "Bearish"
        result["bos"] = "Bearish BOS"
        result["bear"] += 0.7

    elif last["EMA20"] > last["EMA50"]:
        result["structure"] = "Bullish"

    elif last["EMA20"] < last["EMA50"]:
        result["structure"] = "Bearish"

    # Liquidity sweeps are optional evidence

    if last["Low"] < old_low and last["Close"] > old_low:
        result["sweep"] = "Sell-side sweep"
        result["bull"] += 0.6

    elif last["High"] > old_high and last["Close"] < old_high:
        result["sweep"] = "Buy-side sweep"
        result["bear"] += 0.6

    # Premium and discount

    range_high = float(df["High"].iloc[-50:].max())
    range_low = float(df["Low"].iloc[-50:].min())
    midpoint = (range_high + range_low) / 2

    if last["Close"] < midpoint:
        result["zone"] = "Discount"
    elif last["Close"] > midpoint:
        result["zone"] = "Premium"
    else:
        result["zone"] = "Equilibrium"

    # Simplified recent order-block candidate

    recent = df.iloc[-25:-1]

    if result["structure"] == "Bullish":

        opposite = recent[
            recent["Close"] < recent["Open"]
        ]

        if not opposite.empty:
            candle = opposite.iloc[-1]

            result["ob"] = (
                float(candle["Low"]),
                float(candle["High"]),
                "Bullish OB"
            )

            result["bull"] += 0.4

    elif result["structure"] == "Bearish":

        opposite = recent[
            recent["Close"] > recent["Open"]
        ]

        if not opposite.empty:
            candle = opposite.iloc[-1]

            result["ob"] = (
                float(candle["Low"]),
                float(candle["High"]),
                "Bearish OB"
            )

            result["bear"] += 0.4

    # Fair Value Gap candidate

    for i in range(len(df) - 1, 2, -1):

        if i < len(df) - 25:
            break

        first = df.iloc[i - 2]
        third = df.iloc[i]

        if first["High"] < third["Low"]:

            result["fvg"] = (
                float(first["High"]),
                float(third["Low"]),
                "Bullish FVG"
            )

            result["bull"] += 0.3
            break

        if first["Low"] > third["High"]:

            result["fvg"] = (
                float(third["High"]),
                float(first["Low"]),
                "Bearish FVG"
            )

            result["bear"] += 0.3
            break

    return result


# ======================================================
# TRADE TARGET ASSESSMENT
# This labels obstacles; it NEVER cancels a signal.
# ======================================================

def assess_target(direction, entry, target, h1):

    if h1.empty:
        return "Not enough data to assess"

    recent = h1.iloc[-100:]

    if direction == "BUY":

        levels = recent["High"]
        levels = levels[
            (levels > entry) & (levels < target)
        ]

    else:

        levels = recent["Low"]
        levels = levels[
            (levels < entry) & (levels > target)
        ]

    if levels.empty:
        return "No historical obstacle identified"

    nearest = (
        float(levels.min())
        if direction == "BUY"
        else float(levels.max())
    )

    distance = abs(nearest - entry)
    required = abs(target - entry)

    if distance < required * 0.5:
        return f"Challenging — level near {nearest:.5f}"

    return f"Possible — level near {nearest:.5f}"


# ======================================================
# MARKET ANALYSIS ENGINE
# ======================================================

def analyse_market(symbol):

    data = get_market_data(symbol)

    for tf in ["M5", "M15", "H1", "H4"]:
        if data[tf].empty:
            return None

    m5 = data["M5"]
    m15 = data["M15"]
    h1 = data["H1"]
    h4 = data["H4"]

    last = m15.iloc[-1]

    entry = float(last["Close"])
    atr = float(last["ATR"])
    rsi = float(last["RSI"])

    score = 0.0
    reasons = []

    # H4 trend

    h4_score = trend_direction(h4)
    score += h4_score * 1.0

    if h4_score > 0:
        reasons.append("H4 bullish direction")
    elif h4_score < 0:
        reasons.append("H4 bearish direction")

    # H1 trend

    h1_score = trend_direction(h1)
    score += h1_score * 1.0

    if h1_score > 0:
        reasons.append("H1 bullish trend")
    elif h1_score < 0:
        reasons.append("H1 bearish trend")

    # M15 trend

    m15_score = trend_direction(m15)
    score += m15_score * 1.0

    if m15_score > 0:
        reasons.append("M15 bullish trend")
    elif m15_score < 0:
        reasons.append("M15 bearish trend")

    # RSI momentum

    if 52 <= rsi <= 70:
        score += 0.8
        reasons.append("Bullish RSI momentum")

    elif 30 <= rsi <= 48:
        score -= 0.8
        reasons.append("Bearish RSI momentum")

    # Breakout strategy

    resistance = float(last["RESISTANCE"])
    support = float(last["SUPPORT"])

    if entry > resistance:
        score += 1.2
        reasons.append("Resistance breakout")

    elif entry < support:
        score -= 1.2
        reasons.append("Support breakdown")

    # Trend pullback strategy

    if (
        last["Close"] > last["EMA50"]
        and last["Low"] <= last["EMA20"]
        and last["Close"] > last["EMA20"]
    ):
        score += 0.8
        reasons.append("Bullish trend pullback")

    elif (
        last["Close"] < last["EMA50"]
        and last["High"] >= last["EMA20"]
        and last["Close"] < last["EMA20"]
    ):
        score -= 0.8
        reasons.append("Bearish trend pullback")

    # Support and resistance proximity

    if abs(entry - support) <= atr * 0.4:
        score += 0.4
        reasons.append("Near support")

    if abs(entry - resistance) <= atr * 0.4:
        score -= 0.4
        reasons.append("Near resistance")

    # SMC / ICT enhancement

    smc = smc_analysis(m15)

    score += smc["bull"]
    score -= smc["bear"]

    if smc["bos"] != "None":
        reasons.append(smc["bos"])

    if smc["sweep"] != "None":
        reasons.append(smc["sweep"])

    # M5 timing is displayed as context.
    # It does NOT require a sweep or block the trade.

    m5_score = trend_direction(m5)

    if m5_score > 0:
        m5_timing = "Bullish"
    elif m5_score < 0:
        m5_timing = "Bearish"
    else:
        m5_timing = "Mixed"

    # Directional bias and signal are separate.

    if score >= 2.5:
        bias = "Bullish"
        signal = "BUY"

    elif score <= -2.5:
        bias = "Bearish"
        signal = "SELL"

    else:
        bias = "Neutral"
        signal = "WAIT"

    # A disagreement is a warning, not an automatic veto.

    warnings = []

    if signal == "BUY" and m5_score < 0:
        warnings.append("M5 timing currently opposes BUY")

    if signal == "SELL" and m5_score > 0:
        warnings.append("M5 timing currently opposes SELL")

    if h4_score != 0 and h1_score != 0:
        if h4_score != h1_score:
            warnings.append("H4 and H1 disagree")

    # Entry and risk levels

    if signal == "BUY":

        swing_low = float(m15["Low"].iloc[-20:].min())

        stop = min(
            swing_low,
            entry - atr * 1.2
        )

        risk = entry - stop

        if risk <= 0:
            signal = "WAIT"
            stop = risk = None
            tp1 = tp2 = tp3 = None

        else:
            tp1 = entry + risk * 2
            tp2 = entry + risk * 3
            tp3 = entry + risk * 4

    elif signal == "SELL":

        swing_high = float(m15["High"].iloc[-20:].max())

        stop = max(
            swing_high,
            entry + atr * 1.2
        )

        risk = stop - entry

        if risk <= 0:
            signal = "WAIT"
            stop = risk = None
            tp1 = tp2 = tp3 = None

        else:
            tp1 = entry - risk * 2
            tp2 = entry - risk * 3
            tp3 = entry - risk * 4

    else:
        stop = risk = None
        tp1 = tp2 = tp3 = None

    # Target assessments never change BUY/SELL/WAIT.

    target_status = {}

    if signal in ["BUY", "SELL"]:

        target_status = {
            "TP1": assess_target(signal, entry, tp1, h1),
            "TP2": assess_target(signal, entry, tp2, h1),
            "TP3": assess_target(signal, entry, tp3, h1)
        }

    # Potential market destination

    if signal == "BUY":

        highs = h1["High"].iloc[-50:]
        future_levels = highs[highs > entry]

        objective = (
            float(future_levels.min())
            if not future_levels.empty
            else float(highs.max())
        )

    elif signal == "SELL":

        lows = h1["Low"].iloc[-50:]
        future_levels = lows[lows < entry]

        objective = (
            float(future_levels.max())
            if not future_levels.empty
            else float(lows.min())
        )

    else:
        objective = None

    return {
        "market": symbol,
        "signal": signal,
        "bias": bias,
        "score": round(score, 2),
        "entry": entry,
        "sl": stop,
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
        "sweep": smc["sweep"],
        "liquidity_high": smc["liquidity_high"],
        "liquidity_low": smc["liquidity_low"],
        "ob": smc["ob"],
        "fvg": smc["fvg"],
        "zone": smc["zone"],
        "objective": objective,
        "target_status": target_status,
        "data": data
    }


# ======================================================
# NEWS
# ======================================================

@st.cache_data(ttl=600, show_spinner=False)
def get_news():

    articles = []

    for url in NEWS_FEEDS:

        try:
            feed = feedparser.parse(url)

            for item in feed.entries[:20]:

                articles.append({
                    "title": item.get("title", "No title"),
                    "published": item.get(
                        "published", "Date unavailable"
                    ),
                    "link": item.get("link", "")
                })

        except Exception:
            pass

    return articles[:20]


# ======================================================
# DAILY HISTORY
# ======================================================

def save_history(results):

    file = "lopez_daily_history.csv"
    today = datetime.now(TZ).strftime("%Y-%m-%d")

    rows = []

    for r in results:

        rows.append({
            "Date": today,
            "Time": datetime.now(TZ).strftime("%H:%M:%S"),
            "Market": r["market"],
            "Bias": r["bias"],
            "Signal": r["signal"],
            "Score": r["score"],
            "Entry": r["entry"]
        })

    if not rows:
        return

    new = pd.DataFrame(rows)

    try:
        old = pd.read_csv(file)
    except FileNotFoundError:
        old = pd.DataFrame()

    combined = pd.concat(
        [old, new],
        ignore_index=True
    )

    combined = combined.drop_duplicates(
        subset=["Date", "Market"],
        keep="last"
    )

    combined.to_csv(file, index=False)


# ======================================================
# SCANNER
# ======================================================

def run_full_scan():

    results = []

    progress = st.progress(0)
    status = st.empty()

    for i, symbol in enumerate(MARKETS):

        status.write(f"Analysing {symbol}...")

        try:
            result = analyse_market(symbol)

            if result:
                results.append(result)

        except Exception:
            pass

        progress.progress(
            (i + 1) / len(MARKETS)
        )

    progress.empty()
    status.empty()

    save_history(results)

    return results


if "results" not in st.session_state:
    st.session_state.results = []

if "last_scan_refresh" not in st.session_state:
    st.session_state.last_scan_refresh = None

manual_scan = st.button(
    "🔎 SCAN ALL 14 MARKETS",
    use_container_width=True
)

should_scan = manual_scan

if auto_scan and (
    st.session_state.last_scan_refresh != refresh_count
):
    should_scan = True

if should_scan:

    with st.spinner("LOPEZ FX AI is analysing..."):

        st.session_state.results = run_full_scan()

        st.session_state.last_scan_refresh = refresh_count

    st.success("Market scan completed.")

results = st.session_state.results


# ======================================================
# TABS
# ======================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "💬 AI CHAT",
    "📊 TRADING TERMINAL",
    "📰 NEWS CENTRE",
    "📅 DAILY HISTORY"
])


# ======================================================
# CHAT
# ======================================================

with tab1:

    st.subheader("Chat with LOPEZ FX AI")

    question = st.text_input(
        "Ask about forex, SMC/ICT or risk management"
    )

    if st.button("Ask AI"):

        q = question.lower()

        if "liquidity" in q:

            st.write(
                "Liquidity may be found around equal highs, "
                "equal lows, previous highs and previous lows. "
                "These can become potential market objectives."
            )

        elif "order block" in q or q == "ob":

            st.write(
                "An order block is a potential reaction zone "
                "often identified around the last opposing "
                "candle before displacement. It is not a "
                "guaranteed reversal."
            )

        elif "fvg" in q:

            st.write(
                "A Fair Value Gap is a three-candle imbalance. "
                "Price may revisit it, but this is not guaranteed."
            )

        elif "risk" in q:

            st.write(
                "Risk depends on stop-loss distance, position "
                "size and verified broker contract specifications."
            )

        else:

            st.write(
                "This is a rule-based educational helper, "
                "not a connected large language model."
            )


# ======================================================
# TRADING TERMINAL
# ======================================================

with tab2:

    st.subheader("Market Analysis")

    if results:

        selected = next(
            (
                r for r in results
                if r["market"] == selected_market
            ),
            None
        )

        if selected:

            if selected["signal"] == "BUY":
                st.success("BUY")

            elif selected["signal"] == "SELL":
                st.error("SELL")

            else:
                st.warning("WAIT")

            c1, c2, c3 = st.columns(3)

            c1.metric("Market bias", selected["bias"])
            c2.metric("Strategy score", selected["score"])
            c3.metric("RSI", round(selected["rsi"], 2))

            st.write("**M5 timing:**", selected["m5_timing"])
            st.write("**Market structure:**", selected["structure"])
            st.write("**BOS:**", selected["bos"])
            st.write("**Premium / Discount:**", selected["zone"])

            st.write(
                "**Buy-side liquidity:**",
                f'{selected["liquidity_high"]:.5f}'
            )

            st.write(
                "**Sell-side liquidity:**",
                f'{selected["liquidity_low"]:.5f}'
            )

            st.write(
                "**Liquidity sweep:**",
                selected["sweep"]
            )

            if selected["objective"] is not None:
                st.write(
                    "**Potential market objective:**",
                    f'{selected["objective"]:.5f}'
                )
            else:
                st.write(
                    "**Market objective:** No clear objective yet."
                )

            if selected["ob"]:

                low, high, label = selected["ob"]

                st.write(
                    f"**Order block:** {label} "
                    f"({low:.5f} – {high:.5f})"
                )

            else:
                st.write("**Order block:** Not identified")

            if selected["fvg"]:

                low, high, label = selected["fvg"]

                st.write(
                    f"**FVG:** {label} "
                    f"({low:.5f} – {high:.5f})"
                )

            else:
                st.write("**FVG:** Not identified")

            st.divider()

            if selected["signal"] in ["BUY", "SELL"]:

                st.subheader("Trade plan")

                st.metric(
                    "Entry",
                    f'{selected["entry"]:.5f}'
                )

                st.metric(
                    "Stop loss",
                    f'{selected["sl"]:.5f}'
                )

                for label, key in [
                    ("TP1 — 1:2", "tp1"),
                    ("TP2 — 1:3", "tp2"),
                    ("TP3 — 1:4", "tp3")
                ]:

                    st.metric(
                        label,
                        f'{selected[key]:.5f}'
                    )

                    st.caption(
                        selected["target_status"].get(
                            key.replace(" — 1:2", "")
                               .replace(" — 1:3", "")
                               .replace(" — 1:4", ""),
                            "Not assessed"
                        )
                    )

            else:

                st.info(
                    "No trade plan. The combined strategy score "
                    "does not currently meet the signal threshold."
                )

            if selected["warnings"]:

                st.subheader("Warnings")

                for warning in selected["warnings"]:
                    st.warning(warning)

            st.subheader("Why this signal?")

            if selected["reasons"]:

                for reason in selected["reasons"]:
                    st.write("•", reason)

            else:
                st.write("No strong strategy evidence.")

            st.line_chart(
                selected["data"]["M15"]["Close"]
            )

        st.divider()

        st.subheader("All 14 Markets")

        table = []

        for r in results:

            table.append({
                "Market": r["market"],
                "Bias": r["bias"],
                "Signal": r["signal"],
                "Score": r["score"],
                "RSI": round(r["rsi"], 2),
                "M5 timing": r["m5_timing"],
                "Entry": round(r["entry"], 5)
            })

        st.dataframe(
            pd.DataFrame(table),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("Press SCAN ALL 14 MARKETS to begin.")


# ======================================================
# NEWS CENTRE
# ======================================================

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

        st.warning("News feed unavailable.")


# ======================================================
# DAILY HISTORY
# ======================================================

with tab4:

    st.subheader("Daily Market History")

    try:

        history = pd.read_csv(
            "lopez_daily_history.csv"
        )

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download history",
            history.to_csv(index=False),
            file_name="lopez_daily_history.csv",
            mime="text/csv"
        )

    except FileNotFoundError:

        st.info("No daily history available yet.")


# ======================================================
# FOOTER
# ======================================================

st.divider()

st.caption(
    f"LOPEZ FX AI PRO | {broker} | "
    f"Kenya time: "
    f"{datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S')}"
)

st.caption(
    "Experimental analysis. Strategy scores are not "
    "win probabilities. No automatic trade execution."
)
