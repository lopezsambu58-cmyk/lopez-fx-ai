import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import feedparser

from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from streamlit_autorefresh import st_autorefresh

# =========================================================
# LOPEZ FX AI PRO
# Multi-strategy engine with SMC/ICT enhancement
# Analysis only — no automatic trade execution
# =========================================================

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
    "Multi-strategy market analysis with SMC/ICT enhancement"
)

st.warning(
    "Analysis only. Signals are experimental, not guaranteed. "
    "Yahoo Finance data is not broker execution data. "
    "XAUUSD uses GC=F gold futures as a proxy."
)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("⚙️ Settings")

broker = st.sidebar.selectbox(
    "Broker account",
    ["FBS Standard USD", "FXPesa Standard USD"]
)

auto_scan = st.sidebar.checkbox(
    "Automatic scanning every 5 minutes",
    value=True
)

if auto_scan:
    refresh_count = st_autorefresh(
        interval=300000,
        key="lopez_auto_refresh"
    )
else:
    refresh_count = 0

st.sidebar.caption(
    "Automatic scanning only works while this app is open."
)

selected_market = st.sidebar.selectbox(
    "Choose market",
    list(MARKETS.keys())
)

st.sidebar.divider()

st.sidebar.caption("Timeframe responsibilities")
st.sidebar.write("H4 — Major direction")
st.sidebar.write("H1 — Structure confirmation")
st.sidebar.write("M15 — Main setup")
st.sidebar.write("M5 — Entry refinement")

# =========================================================
# MARKET DATA
# =========================================================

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

        if not all(col in df.columns for col in required):
            return pd.DataFrame()

        df = df[required].copy()

        for col in required:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

        df = df.dropna()

        if len(df) < 30:
            return pd.DataFrame()

        return df

    except Exception:
        return pd.DataFrame()


def get_market_data(symbol):

    ticker = MARKETS[symbol]

    m5 = get_data(ticker, "5m", "5d")
    m15 = get_data(ticker, "15m", "60d")
    h1 = get_data(ticker, "1h", "730d")

    if h1.empty:
        h4 = pd.DataFrame()
    else:
        h4 = h1.resample("4h").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last"
        }).dropna()

    daily = get_data(ticker, "1d", "2y")

    return {
        "M5": m5,
        "M15": m15,
        "H1": h1,
        "H4": h4,
        "D1": daily
    }


# =========================================================
# INDICATORS
# =========================================================

def add_indicators(df):

    if df.empty:
        return df

    data = df.copy()

    data["EMA20"] = data["Close"].ewm(
        span=20,
        adjust=False
    ).mean()

    data["EMA50"] = data["Close"].ewm(
        span=50,
        adjust=False
    ).mean()

    delta = data["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["RSI"] = 100 - (100 / (1 + rs))

    previous_close = data["Close"].shift(1)

    tr = pd.concat([
        data["High"] - data["Low"],
        (data["High"] - previous_close).abs(),
        (data["Low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    data["ATR"] = tr.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    data["RESISTANCE"] = (
        data["High"].rolling(20).max().shift(1)
    )

    data["SUPPORT"] = (
        data["Low"].rolling(20).min().shift(1)
    )

    return data.dropna()


# =========================================================
# SMC / ICT ANALYSIS
# =========================================================

def smc_analysis(df):

    result = {
        "structure": "Unclear",
        "bos": "None",
        "liquidity": "Not identified",
        "sweep": "None",
        "order_block": None,
        "fvg": None,
        "zone": "Unclear",
        "bull_points": 0.0,
        "bear_points": 0.0
    }

    if len(df) < 30:
        return result

    data = df.copy()

    last = data.iloc[-1]

    previous_high = data["High"].iloc[-21:-1].max()
    previous_low = data["Low"].iloc[-21:-1].min()

    # Market structure / BOS

    if last["Close"] > previous_high:
        result["structure"] = "Bullish"
        result["bos"] = "Bullish BOS"
        result["bull_points"] += 0.7

    elif last["Close"] < previous_low:
        result["structure"] = "Bearish"
        result["bos"] = "Bearish BOS"
        result["bear_points"] += 0.7

    elif data["EMA20"].iloc[-1] > data["EMA50"].iloc[-1]:
        result["structure"] = "Bullish"

    elif data["EMA20"].iloc[-1] < data["EMA50"].iloc[-1]:
        result["structure"] = "Bearish"

    # Liquidity sweep

    if (
        last["Low"] < previous_low
        and last["Close"] > previous_low
    ):
        result["sweep"] = "Sell-side liquidity sweep"
        result["bull_points"] += 0.6

    elif (
        last["High"] > previous_high
        and last["Close"] < previous_high
    ):
        result["sweep"] = "Buy-side liquidity sweep"
        result["bear_points"] += 0.6

    # Liquidity pools

    result["liquidity"] = (
        f"Buy-side: {previous_high:.5f} | "
        f"Sell-side: {previous_low:.5f}"
    )

    # Premium / discount

    range_high = data["High"].iloc[-50:].max()
    range_low = data["Low"].iloc[-50:].min()
    midpoint = (range_high + range_low) / 2

    if last["Close"] < midpoint:
        result["zone"] = "Discount"

    elif last["Close"] > midpoint:
        result["zone"] = "Premium"

    else:
        result["zone"] = "Equilibrium"

    # Order block: most recent opposite candle

    recent = data.iloc[-25:-1]

    if result["structure"] == "Bullish":

        opposite = recent[
            recent["Close"] < recent["Open"]
        ]

        if not opposite.empty:
            candle = opposite.iloc[-1]

            result["order_block"] = (
                float(candle["Low"]),
                float(candle["High"]),
                "Bullish OB"
            )

            result["bull_points"] += 0.4

    elif result["structure"] == "Bearish":

        opposite = recent[
            recent["Close"] > recent["Open"]
        ]

        if not opposite.empty:
            candle = opposite.iloc[-1]

            result["order_block"] = (
                float(candle["Low"]),
                float(candle["High"]),
                "Bearish OB"
            )

            result["bear_points"] += 0.4

    # Fair Value Gap

    for i in range(len(data) - 1, max(1, len(data) - 25), -1):

        first = data.iloc[i - 2]
        third = data.iloc[i]

        if first["High"] < third["Low"]:

            result["fvg"] = (
                float(first["High"]),
                float(third["Low"]),
                "Bullish FVG"
            )

            result["bull_points"] += 0.3
            break

        if first["Low"] > third["High"]:

            result["fvg"] = (
                float(third["High"]),
                float(first["Low"]),
                "Bearish FVG"
            )

            result["bear_points"] += 0.3
            break

    return result


# =========================================================
# MULTI-STRATEGY DECISION ENGINE
# =========================================================

def trend_points(df):

    if len(df) < 55:
        return 0.0

    last = df.iloc[-1]

    if (
        last["EMA20"] > last["EMA50"]
        and last["Close"] > last["EMA20"]
    ):
        return 1.0

    if (
        last["EMA20"] < last["EMA50"]
        and last["Close"] < last["EMA20"]
    ):
        return -1.0

    return 0.0


def analyse_market(symbol):

    raw = get_market_data(symbol)

    data = {}

    for timeframe, frame in raw.items():

        if timeframe == "D1":
            continue

        data[timeframe] = add_indicators(frame)

    if any(
        data.get(tf, pd.DataFrame()).empty
        for tf in ["M5", "M15", "H1", "H4"]
    ):
        return None

    h4 = data["H4"]
    h1 = data["H1"]
    m15 = data["M15"]
    m5 = data["M5"]

    last = m15.iloc[-1]

    entry = float(last["Close"])
    atr = float(last["ATR"])
    rsi = float(last["RSI"])

    score = 0.0
    reasons = []

    # H4 direction

    h4_score = trend_points(h4)
    score += h4_score

    if h4_score > 0:
        reasons.append("H4 bullish trend")

    elif h4_score < 0:
        reasons.append("H4 bearish trend")

    # H1 confirmation

    h1_score = trend_points(h1)
    score += h1_score

    if h1_score > 0:
        reasons.append("H1 bullish structure")

    elif h1_score < 0:
        reasons.append("H1 bearish structure")

    # M15 EMA trend

    m15_score = trend_points(m15)
    score += m15_score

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

    # Breakout

    resistance = float(last["RESISTANCE"])
    support = float(last["SUPPORT"])

    if entry > resistance:
        score += 1.2
        reasons.append("Resistance breakout")

    elif entry < support:
        score -= 1.2
        reasons.append("Support breakdown")

    # Trend pullback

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

    # Support / resistance proximity

    if abs(entry - support) <= atr * 0.4:
        score += 0.4
        reasons.append("Near support")

    if abs(entry - resistance) <= atr * 0.4:
        score -= 0.4
        reasons.append("Near resistance")

    # SMC / ICT is additional evidence, not a gatekeeper

    smc = smc_analysis(m15)

    score += smc["bull_points"]
    score -= smc["bear_points"]

    if smc["bos"] != "None":
        reasons.append(smc["bos"])

    if smc["sweep"] != "None":
        reasons.append(smc["sweep"])

    # M5 refinement

    m5_score = trend_points(m5)

    if m5_score > 0:
        reasons.append("M5 bullish timing")

    elif m5_score < 0:
        reasons.append("M5 bearish timing")

    # Decision

    if score >= 3.0:
        signal = "BUY"

    elif score <= -3.0:
        signal = "SELL"

    else:
        signal = "WAIT"

    # Confidence is a rule-score measure, not a
    # statistically calibrated probability.

    confidence = min(
        95,
        int(abs(score) / 7.0 * 100)
    )

    # Entry, SL and three targets

    if signal == "BUY":

        swing_low = float(m15["Low"].iloc[-20:].min())

        stop = min(
            swing_low,
            entry - atr * 1.2
        )

        risk = entry - stop

        if risk <= 0:
            return None

        tp1 = entry + risk * 2
        tp2 = entry + risk * 3
        tp3 = entry + risk * 4

        destination = float(
            h1["High"].iloc[-50:].max()
        )

        if destination <= entry:
            destination = float(
                h1["High"].max()
            )

        direction = "Bullish"

    elif signal == "SELL":

        swing_high = float(m15["High"].iloc[-20:].max())

        stop = max(
            swing_high,
            entry + atr * 1.2
        )

        risk = stop - entry

        if risk <= 0:
            return None

        tp1 = entry - risk * 2
        tp2 = entry - risk * 3
        tp3 = entry - risk * 4

        destination = float(
            h1["Low"].iloc[-50:].min()
        )

        if destination >= entry:
            destination = float(
                h1["Low"].min()
            )

        direction = "Bearish"

    else:

        stop = None
        tp1 = None
        tp2 = None
        tp3 = None
        risk = None
        destination = None
        direction = "Unconfirmed"

    # TP feasibility against nearest opposing
    # H1 structure level.

    target_status = {}

    if signal == "BUY":

        obstacles = h1["High"].iloc[-100:]
        obstacles = obstacles[obstacles > entry]

        obstacle = (
            float(obstacles.min())
            if not obstacles.empty else None
        )

    elif signal == "SELL":

        obstacles = h1["Low"].iloc[-100:]
        obstacles = obstacles[obstacles < entry]

        obstacle = (
            float(obstacles.max())
            if not obstacles.empty else None
        )

    else:
        obstacle = None

    if signal in ["BUY", "SELL"]:

        targets = {
            "TP1 (1:2)": tp1,
            "TP2 (1:3)": tp2,
            "TP3 (1:4)": tp3
        }

        for name, target in targets.items():

            if obstacle is None:
                status = "Possible — no nearby obstacle identified"

            elif signal == "BUY":

                if obstacle >= target:
                    status = "Reasonable"

                elif obstacle > entry:
                    status = "Challenging — opposing level ahead"

                else:
                    status = "Unlikely"

            else:

                if obstacle <= target:
                    status = "Reasonable"

                elif obstacle < entry:
                    status = "Challenging — opposing level ahead"

                else:
                    status = "Unlikely"

            target_status[name] = status

        # Avoid recommending a setup if even TP1
        # is blocked before reaching 2R.

        if obstacle is not None:

            if signal == "BUY" and obstacle < tp1:
                signal = "WAIT"

            elif signal == "SELL" and obstacle > tp1:
                signal = "WAIT"

    # Market destination description

    if signal == "BUY":
        objective = (
            f"Potential upward objective: "
            f"{destination:.5f}"
        )

    elif signal == "SELL":
        objective = (
            f"Potential downward objective: "
            f"{destination:.5f}"
        )

    else:
        objective = (
            "No sufficiently clear trade objective yet."
        )

    return {
        "market": symbol,
        "signal": signal,
        "score": round(score, 2),
        "confidence": confidence,
        "entry": entry,
        "sl": stop,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp3,
        "risk": risk,
        "rsi": rsi,
        "atr": atr,
        "reasons": reasons,
        "structure": smc["structure"],
        "bos": smc["bos"],
        "liquidity": smc["liquidity"],
        "sweep": smc["sweep"],
        "ob": smc["order_block"],
        "fvg": smc["fvg"],
        "zone": smc["zone"],
        "objective": objective,
        "obstacle": obstacle,
        "target_status": target_status,
        "data": data,
        "broker": broker
    }


# =========================================================
# MARKET NEWS
# =========================================================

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
                        "published",
                        "Date unavailable"
                    ),
                    "link": item.get("link", "")
                })

        except Exception:
            pass

    return articles[:20]


# =========================================================
# DAILY HISTORY
# =========================================================

def save_history(results):

    file = "lopez_daily_history.csv"

    rows = []

    today = datetime.now(TZ).strftime("%Y-%m-%d")

    for result in results:

        rows.append({
            "Date": today,
            "Time": datetime.now(TZ).strftime("%H:%M:%S"),
            "Market": result["market"],
            "Signal": result["signal"],
            "Entry": result["entry"],
            "Score": result["score"],
            "Confidence": result["confidence"]
        })

    if not rows:
        return

    new = pd.DataFrame(rows)

    try:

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

    except Exception:
        pass


# =========================================================
# SCANNING
# =========================================================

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

if auto_scan:

    if (
        st.session_state.last_scan_refresh
        != refresh_count
    ):
        should_scan = True

if should_scan:

    with st.spinner(
        "LOPEZ FX AI is analysing the markets..."
    ):

        st.session_state.results = run_full_scan()

        st.session_state.last_scan_refresh = (
            refresh_count
        )

    st.success("Market scan completed.")

results = st.session_state.results


# =========================================================
# TABS
# =========================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "💬 AI CHAT",
    "📊 TRADING TERMINAL",
    "📰 NEWS CENTRE",
    "📅 DAILY HISTORY"
])


# =========================================================
# AI CHAT
# =========================================================

with tab1:

    st.subheader("Chat with LOPEZ FX AI")

    st.info(
        "Ask about market structure, strategies, "
        "liquidity, order blocks, FVGs and risk management."
    )

    question = st.text_input(
        "Ask LOPEZ FX AI",
        placeholder="Example: What is a liquidity objective?"
    )

    if st.button("Ask AI"):

        q = question.lower()

        if "liquidity" in q:

            st.write(
                "Liquidity refers to areas where stop "
                "orders may cluster, such as equal highs, "
                "equal lows and previous day highs/lows. "
                "These areas can act as potential price objectives."
            )

        elif "order block" in q or "ob" in q:

            st.write(
                "An order block is commonly identified "
                "as the last opposing candle before a "
                "strong displacement. It is a potential "
                "reaction zone, not a guaranteed reversal."
            )

        elif "fvg" in q or "fair value" in q:

            st.write(
                "A Fair Value Gap is a three-candle "
                "imbalance. Price may revisit it, but "
                "a revisit is not guaranteed."
            )

        elif "risk" in q:

            st.write(
                "Risk should be based on the distance "
                "between entry and stop loss, position size, "
                "and the broker's verified contract specifications."
            )

        else:

            st.write(
                "I can explain the built-in trading concepts. "
                "This chat is a rule-based helper, not a "
                "connected large language model."
            )


# =========================================================
# TRADING TERMINAL
# =========================================================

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

            signal = selected["signal"]

            if signal == "BUY":
                st.success("BUY SIGNAL")

            elif signal == "SELL":
                st.error("SELL SIGNAL")

            else:
                st.warning("WAIT — NO CLEAR SETUP")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Signal strength",
                f'{selected["confidence"]}%'
            )

            c2.metric(
                "Strategy score",
                selected["score"]
            )

            c3.metric(
                "RSI",
                f'{selected["rsi"]:.2f}'
            )

            st.write(
                "**Market structure:**",
                selected["structure"]
            )

            st.write(
                "**BOS:**",
                selected["bos"]
            )

            st.write(
                "**Premium / Discount:**",
                selected["zone"]
            )

            st.write(
                "**Liquidity pools:**",
                selected["liquidity"]
            )

            st.write(
                "**Liquidity sweep:**",
                selected["sweep"]
            )

            st.write(
                "**Market objective:**",
                selected["objective"]
            )

            if selected["ob"]:

                low, high, label = selected["ob"]

                st.write(
                    f"**Order block:** {label} "
                    f"({low:.5f} – {high:.5f})"
                )

            else:

                st.write(
                    "**Order block:** No clear recent zone"
                )

            if selected["fvg"]:

                low, high, label = selected["fvg"]

                st.write(
                    f"**Fair Value Gap:** {label} "
                    f"({low:.5f} – {high:.5f})"
                )

            else:

                st.write(
                    "**Fair Value Gap:** None identified"
                )

            st.divider()

            if signal in ["BUY", "SELL"]:

                st.subheader("Trade plan")

                st.metric(
                    "Entry",
                    f'{selected["entry"]:.5f}'
                )

                st.metric(
                    "Stop loss",
                    f'{selected["sl"]:.5f}'
                )

                targets = [
                    ("TP1 — 1:2", "tp1"),
                    ("TP2 — 1:3", "tp2"),
                    ("TP3 — 1:4", "tp3")
                ]

                for label, key in targets:

                    st.metric(
                        label,
                        f'{selected[key]:.5f}'
                    )

                    st.caption(
                        selected["target_status"].get(
                            label,
                            "Not assessed"
                        )
                    )

            else:

                st.info(
                    "No trade plan: the current evidence "
                    "does not justify an entry."
                )

            st.divider()

            st.subheader("Why did LOPEZ choose this signal?")

            if selected["reasons"]:

                for reason in selected["reasons"]:
                    st.write("•", reason)

            else:

                st.write(
                    "No strong strategy confirmation."
                )

            st.subheader("Price chart")

            st.line_chart(
                selected["data"]["M15"]["Close"]
            )

        else:

            st.info(
                "The selected market has no available data."
            )

        st.divider()

        st.subheader("All 14 Markets")

        table_rows = []

        for r in results:

            table_rows.append({
                "Market": r["market"],
                "Signal": r["signal"],
                "Score": r["score"],
                "Confidence": f'{r["confidence"]}%',
                "RSI": round(r["rsi"], 2),
                "Entry": round(r["entry"], 5)
            })

        st.dataframe(
            pd.DataFrame(table_rows),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Press SCAN ALL 14 MARKETS to begin analysis."
        )


# =========================================================
# NEWS CENTRE
# =========================================================

with tab3:

    st.subheader("Economic News Centre")

    news = get_news()

    if news:

        st.write(
            f"{len(news)} news articles available"
        )

        for item in news:

            st.markdown(
                f"**{item['title']}**"
            )

            st.caption(item["published"])

            if item["link"]:
                st.markdown(
                    f"[Read article]({item['link']})"
                )

            st.divider()

    else:

        st.warning(
            "News feed unavailable. Check again later."
        )


# =========================================================
# DAILY HISTORY
# =========================================================

with tab4:

    st.subheader("Daily Market History")

    st.write(
        "The app records the latest scan for each market "
        "on each date."
    )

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
            "Download daily history",
            history.to_csv(index=False),
            file_name="lopez_daily_history.csv",
            mime="text/csv"
        )

    except FileNotFoundError:

        st.info(
            "No daily history yet. Run your first scan."
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    f"LOPEZ FX AI PRO | {broker} | "
    f"Kenya time: "
    f"{datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S')}"
)

st.caption(
    "Experimental analysis only. "
    "No live trading or guaranteed signals."
)
