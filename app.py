import streamlit as st
import streamlit_autorefresh
import yfinance as yf
import pandas as pd
import numpy as np
import feedparser
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

# =========================================================
# LOPEZ FX AI — DAILY TRACKING + SMC/ICT
# Automatic refresh: every 5 minutes while app is open.
# Analysis only. No automatic order execution.
# =========================================================

st.set_page_config(
    page_title="LOPEZ FX AI",
    page_icon="📈",
    layout="wide"
)

# Refresh the complete app every 5 minutes.
refresh_count = streamlit_autorefresh.st_autorefresh(
    interval=300000,
    key="lopez_auto_refresh"
)

KENYA_TZ = ZoneInfo("Africa/Nairobi")
HISTORY_FILE = Path("lopez_daily_history.csv")
SIGNAL_FILE = Path("lopez_signal_history.csv")

MARKETS = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "USDCHF": "USDCHF=X",
    "AUDUSD": "AUDUSD=X",
    "NZDUSD": "NZDUSD=X",
    "USDCAD": "USDCAD=X",
    "EURJPY": "EURJPY=X",
    "GBPJPY": "GBPJPY=X",
    "EURGBP": "EURGBP=X",
    "AUDJPY": "AUDJPY=X",
    "GBPCAD": "GBPCAD=X",
    "EURCAD": "EURCAD=X",
    "XAUUSD": "GC=F"
}

BROKERS = ["FBS Standard", "FXPesa Standard"]

NEWS_FEEDS = [
    "https://www.myfxbook.com/rss/latest-forex-news",
    "https://www.myfxbook.com/rss/forex-economic-calendar-events"
]


# =========================================================
# 1. TIME AND HISTORY STORAGE
# =========================================================

def kenya_now():
    return datetime.now(KENYA_TZ)


def load_csv(path):
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception:
        pass

    return pd.DataFrame()


def save_daily_record(record):
    history = load_csv(HISTORY_FILE)

    new_row = pd.DataFrame([record])

    if not history.empty:
        history = history[
            ~(
                (history["Date"] == record["Date"])
                & (history["Market"] == record["Market"])
            )
        ]

    history = pd.concat(
        [history, new_row],
        ignore_index=True
    )

    history.to_csv(HISTORY_FILE, index=False)


def save_signal_event(record):
    history = load_csv(SIGNAL_FILE)

    new_row = pd.DataFrame([record])

    history = pd.concat(
        [history, new_row],
        ignore_index=True
    )

    history.to_csv(SIGNAL_FILE, index=False)


# =========================================================
# 2. MARKET DATA
# =========================================================

@st.cache_data(ttl=180, show_spinner=False)
def download_market(symbol, interval, period):
    try:
        data = yf.download(
            symbol,
            interval=interval,
            period=period,
            progress=False,
            auto_adjust=True,
            threads=False
        )

        if data is None or data.empty:
            return pd.DataFrame()

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data.columns = [
            str(column).lower()
            for column in data.columns
        ]

        required = ["open", "high", "low", "close"]

        if not all(column in data.columns for column in required):
            return pd.DataFrame()

        data = data[required].copy()
        data = data.dropna()
        data = data[~data.index.duplicated(keep="last")]

        return data

    except Exception:
        return pd.DataFrame()


def add_indicators(data):
    df = data.copy()

    if df.empty:
        return df

    df["ema20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    df["ema50"] = df["close"].ewm(
        span=50, adjust=False
    ).mean()

    previous = df["close"].shift(1)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous).abs(),
        (df["low"] - previous).abs()
    ], axis=1).max(axis=1)

    df["atr"] = tr.rolling(14).mean()

    return df.dropna()


def make_h4(hourly):
    if hourly.empty:
        return pd.DataFrame()

    result = hourly.resample("4h").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last"
    })

    return result.dropna()


# =========================================================
# 3. MARKET STRUCTURE
# =========================================================

def find_swings(df, distance=3):
    highs = []
    lows = []

    if len(df) < 30:
        return highs, lows

    for i in range(distance, len(df) - distance):
        high_window = df["high"].iloc[
            i-distance:i+distance+1
        ]

        low_window = df["low"].iloc[
            i-distance:i+distance+1
        ]

        if df["high"].iloc[i] == high_window.max():
            highs.append((i, float(df["high"].iloc[i])))

        if df["low"].iloc[i] == low_window.min():
            lows.append((i, float(df["low"].iloc[i])))

    return highs, lows


def get_structure(df):
    highs, lows = find_swings(df)

    if len(highs) < 2 or len(lows) < 2:
        return "RANGING"

    higher_high = highs[-1][1] > highs[-2][1]
    higher_low = lows[-1][1] > lows[-2][1]

    lower_high = highs[-1][1] < highs[-2][1]
    lower_low = lows[-1][1] < lows[-2][1]

    if higher_high and higher_low:
        return "BULLISH"

    if lower_high and lower_low:
        return "BEARISH"

    return "RANGING"


def get_break(df):
    highs, lows = find_swings(df)

    if not highs or not lows:
        return "NONE"

    close = float(df["close"].iloc[-1])

    if close > highs[-1][1]:
        return "BULLISH BOS"

    if close < lows[-1][1]:
        return "BEARISH BOS"

    return "NO NEW BREAK"


# =========================================================
# 4. LIQUIDITY
# =========================================================

def get_liquidity(df):
    highs, lows = find_swings(df)

    result = {
        "buy_pools": [],
        "sell_pools": [],
        "sweep": "NONE",
        "level": None
    }

    if len(highs) >= 2:
        result["buy_pools"] = [
            highs[-1][1],
            highs[-2][1]
        ]

    if len(lows) >= 2:
        result["sell_pools"] = [
            lows[-1][1],
            lows[-2][1]
        ]

    if len(df) >= 22:
        candle = df.iloc[-1]
        previous = df.iloc[-21:-1]

        old_high = float(previous["high"].max())
        old_low = float(previous["low"].min())

        if (
            float(candle["low"]) < old_low
            and float(candle["close"]) > old_low
        ):
            result["sweep"] = "SELL-SIDE SWEPT"
            result["level"] = old_low

        elif (
            float(candle["high"]) > old_high
            and float(candle["close"]) < old_high
        ):
            result["sweep"] = "BUY-SIDE SWEPT"
            result["level"] = old_high

    return result


# =========================================================
# 5. ORDER BLOCK AND FAIR VALUE GAP
# =========================================================

def find_ob(df, direction):
    recent = df.iloc[-12:-1]

    for _, candle in recent.iloc[::-1].iterrows():

        if direction == "BUY":
            if candle["close"] < candle["open"]:
                return (
                    float(candle["low"]),
                    float(candle["open"])
                )

        if direction == "SELL":
            if candle["close"] > candle["open"]:
                return (
                    float(candle["open"]),
                    float(candle["high"])
                )

    return None


def find_fvg(df, direction):
    for i in range(len(df) - 1, max(1, len(df) - 25), -1):
        first = df.iloc[i-2]
        third = df.iloc[i]

        if direction == "BUY":
            if first["high"] < third["low"]:
                return (
                    float(first["high"]),
                    float(third["low"])
                )

        if direction == "SELL":
            if first["low"] > third["high"]:
                return (
                    float(third["high"]),
                    float(first["low"])
                )

    return None


def displacement(df, direction):
    candle = df.iloc[-1]
    atr = float(candle["atr"])

    if not np.isfinite(atr) or atr <= 0:
        return False

    body = abs(
        float(candle["close"]) - float(candle["open"])
    )

    if direction == "BUY":
        return (
            candle["close"] > candle["open"]
            and body >= atr * 0.8
        )

    return (
        candle["close"] < candle["open"]
        and body >= atr * 0.8
    )


# =========================================================
# 6. PREMIUM AND DISCOUNT
# =========================================================

def get_pd_zone(df):
    recent = df.iloc[-50:]

    high = float(recent["high"].max())
    low = float(recent["low"].min())

    midpoint = (high + low) / 2
    price = float(df["close"].iloc[-1])

    if price > midpoint:
        zone = "PREMIUM"
    elif price < midpoint:
        zone = "DISCOUNT"
    else:
        zone = "EQUILIBRIUM"

    return zone


# =========================================================
# 7. SMC / ICT ANALYSIS
# =========================================================

def analyse_market(market):
    symbol = MARKETS[market]

    hourly_raw = download_market(
        symbol, "1h", "60d"
    )

    m15_raw = download_market(
        symbol, "15m", "5d"
    )

    daily_raw = download_market(
        symbol, "1d", "2y"
    )

    if (
        hourly_raw.empty
        or m15_raw.empty
        or daily_raw.empty
    ):
        return {
            "signal": "WAIT",
            "reason": "Market data unavailable."
        }

    h1 = add_indicators(hourly_raw)
    h4 = add_indicators(make_h4(hourly_raw))
    m15 = add_indicators(m15_raw)

    if (
        len(h1) < 40
        or len(h4) < 25
        or len(m15) < 35
    ):
        return {
            "signal": "WAIT",
            "reason": "Insufficient market history."
        }

    h4_structure = get_structure(h4)
    h1_structure = get_structure(h1)
    m15_structure = get_structure(m15)

    h4_bias = (
        "BULLISH"
        if h4_structure == "BULLISH"
        else "BEARISH"
        if h4_structure == "BEARISH"
        else "NEUTRAL"
    )

    h1_bias = (
        "BULLISH"
        if h1_structure == "BULLISH"
        else "BEARISH"
        if h1_structure == "BEARISH"
        else "NEUTRAL"
    )

    liquidity = get_liquidity(m15)
    pd_zone = get_pd_zone(m15)

    price = float(m15["close"].iloc[-1])
    atr = float(m15["atr"].iloc[-1])

    result = {
        "signal": "WAIT",
        "price": price,
        "h4_bias": h4_bias,
        "h1_bias": h1_bias,
        "m15_structure": m15_structure,
        "break": get_break(m15),
        "sweep": liquidity["sweep"],
        "buy_pools": liquidity["buy_pools"],
        "sell_pools": liquidity["sell_pools"],
        "zone": pd_zone,
        "ob": None,
        "fvg": None,
        "entry": None,
        "sl": None,
        "tp": None,
        "reason": "No complete setup.",
        "timestamp": str(m15.index[-1])
    }

    if not np.isfinite(atr) or atr <= 0:
        result["reason"] = "ATR unavailable."
        return result

    # BUY
    if (
        h4_bias == "BULLISH"
        and h1_bias == "BULLISH"
        and liquidity["sweep"] == "SELL-SIDE SWEPT"
        and m15_structure == "BULLISH"
        and pd_zone == "DISCOUNT"
        and displacement(m15, "BUY")
    ):
        ob = find_ob(m15, "BUY")
        fvg = find_fvg(m15, "BUY")

        if ob and fvg:
            low = max(ob[0], fvg[0])
            high = min(ob[1], fvg[1])

            if low < high and low <= price <= high:
                entry = (low + high) / 2
                sl = liquidity["level"] - atr * 0.15
                risk = entry - sl

                if risk > 0:
                    result.update({
                        "signal": "BUY",
                        "entry": entry,
                        "sl": sl,
                        "tp": entry + 3 * risk,
                        "ob": ob,
                        "fvg": fvg,
                        "reason": "Bullish bias, sell-side sweep, bullish structure, displacement and OB/FVG overlap."
                    })
                    return result

    # SELL
    if (
        h4_bias == "BEARISH"
        and h1_bias == "BEARISH"
        and liquidity["sweep"] == "BUY-SIDE SWEPT"
        and m15_structure == "BEARISH"
        and pd_zone == "PREMIUM"
        and displacement(m15, "SELL")
    ):
        ob = find_ob(m15, "SELL")
        fvg = find_fvg(m15, "SELL")

        if ob and fvg:
            low = max(ob[0], fvg[0])
            high = min(ob[1], fvg[1])

            if low < high and low <= price <= high:
                entry = (low + high) / 2
                sl = liquidity["level"] + atr * 0.15
                risk = sl - entry

                if risk > 0:
                    result.update({
                        "signal": "SELL",
                        "entry": entry,
                        "sl": sl,
                        "tp": entry - 3 * risk,
                        "ob": ob,
                        "fvg": fvg,
                        "reason": "Bearish bias, buy-side sweep, bearish structure, displacement and OB/FVG overlap."
                    })
                    return result

    result["reason"] = (
        "Waiting for liquidity sweep, market structure "
        "confirmation and valid entry zone."
    )

    return result


# =========================================================
# 8. DAILY AND WEEKLY TRACKING
# =========================================================

def record_market(market, result):
    now = kenya_now()

    record = {
        "Date": now.strftime("%Y-%m-%d"),
        "Day": now.strftime("%A"),
        "Time Kenya": now.strftime("%H:%M:%S"),
        "Market": market,
        "Signal": result.get("signal", "WAIT"),
        "Price": result.get("price"),
        "H4 Bias": result.get("h4_bias"),
        "H1 Bias": result.get("h1_bias"),
        "M15 Structure": result.get("m15_structure"),
        "Liquidity Sweep": result.get("sweep"),
        "Premium Discount": result.get("zone"),
        "Entry": result.get("entry"),
        "Stop Loss": result.get("sl"),
        "Take Profit": result.get("tp"),
        "Reason": result.get("reason"),
        "Candle Timestamp": result.get("timestamp")
    }

    save_daily_record(record)

    return record


def run_full_scan():
    rows = []
    now = kenya_now()

    progress = st.progress(0)
    status = st.empty()

    for i, market in enumerate(MARKETS):
        status.write(f"Scanning {market}...")

        try:
            result = analyse_market(market)
            record = record_market(market, result)

            rows.append(record)

            # Log only changes in the signal for each market.
            previous = st.session_state.get(
                f"last_signal_{market}"
            )

            current = result.get("signal", "WAIT")

            if previous != current:
                save_signal_event({
                    "Date": now.strftime("%Y-%m-%d"),
                    "Time Kenya": now.strftime("%H:%M:%S"),
                    "Market": market,
                    "Previous Signal": previous or "NONE",
                    "New Signal": current,
                    "Price": result.get("price")
                })

                st.session_state[
                    f"last_signal_{market}"
                ] = current

        except Exception as error:
            rows.append({
                "Date": now.strftime("%Y-%m-%d"),
                "Day": now.strftime("%A"),
                "Market": market,
                "Signal": "WAIT",
                "Reason": "Analysis error"
            })

        progress.progress((i + 1) / len(MARKETS))

    status.write("All markets scanned.")

    st.session_state["latest_scan"] = pd.DataFrame(rows)
    st.session_state["last_scan_time"] = now.strftime(
        "%Y-%m-%d %H:%M:%S"
    )


# =========================================================
# 9. NEWS CENTRE
# =========================================================

@st.cache_data(ttl=600, show_spinner=False)
def get_news():
    articles = []

    for url in NEWS_FEEDS:
        try:
            feed = feedparser.parse(url)

            for item in feed.entries[:20]:
                title = item.get("title", "Untitled")
                lower = title.lower()

                keywords = [
                    "cpi", "inflation", "interest rate",
                    "central bank", "fomc", "payroll",
                    "non-farm", "rate decision", "ecb",
                    "boe", "boj", "rba"
                ]

                impact = (
                    "Potentially high impact"
                    if any(word in lower for word in keywords)
                    else "Unclassified"
                )

                articles.append({
                    "title": title,
                    "published": item.get(
                        "published", "Date unavailable"
                    ),
                    "impact": impact,
                    "link": item.get("link", "")
                })

        except Exception:
            continue

    return articles


# =========================================================
# 10. DASHBOARD
# =========================================================

st.title("📈 LOPEZ FX AI")
st.caption(
    "SMC / ICT | Daily Market History | Automatic 5-Minute Refresh"
)

now = kenya_now()

st.info(
    f"Kenya time: {now.strftime('%A, %d %B %Y — %H:%M:%S')} "
    f"| Automatic refresh number: {refresh_count}"
)

st.warning(
    "Analysis only. Yahoo Finance data may be delayed. "
    "Verify all prices with your broker before considering a trade."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "💬 AI CHAT",
    "📊 LIVE TERMINAL",
    "📅 DAILY HISTORY",
    "📰 NEWS CENTRE"
])


# =========================================================
# CHAT
# =========================================================

with tab1:
    st.subheader("LOPEZ FX AI Chat")

    st.info(
        "This version uses coded market-analysis rules. "
        "It is not yet connected to Gemini."
    )

    question = st.text_input(
        "Ask about market structure, liquidity, SMC or risk."
    )

    if st.button("Ask LOPEZ"):
        if question.strip():
            st.write(
                "Use the Live Terminal for market analysis. "
                "I can explain BOS, CHOCH, liquidity pools, "
                "order blocks, FVGs and risk management."
            )


# =========================================================
# LIVE TERMINAL
# =========================================================

with tab2:
    st.subheader("Automatic Market Scanner")

    broker = st.selectbox(
        "Broker profile",
        BROKERS
    )

    st.caption(
        f"Selected profile: {broker} | Standard | USD"
    )

    st.write(
        "The scanner updates automatically every five minutes "
        "while this page is open."
    )

    if st.button("Scan now"):
        with st.spinner("Scanning 14 markets..."):
            run_full_scan()

    if "latest_scan" in st.session_state:
        st.write(
            "Last scan:",
            st.session_state.get("last_scan_time")
        )

        st.dataframe(
            st.session_state["latest_scan"],
            use_container_width=True,
            hide_index=True
        )

        selected = st.selectbox(
            "View detailed market analysis",
            list(MARKETS.keys())
        )

        if st.button("Show selected market"):
            result = analyse_market(selected)

            st.session_state["detail_result"] = result
            st.session_state["detail_market"] = selected

    if "detail_result" in st.session_state:
        result = st.session_state["detail_result"]

        st.divider()
        st.subheader(
            st.session_state["detail_market"]
        )

        st.write("**Signal:**", result["signal"])
        st.write("**Reason:**", result["reason"])
        st.write("**H4 bias:**", result.get("h4_bias"))
        st.write("**H1 bias:**", result.get("h1_bias"))
        st.write("**M15 structure:**", result.get("m15_structure"))
        st.write("**Liquidity:**", result.get("sweep"))
        st.write("**Premium / Discount:**", result.get("zone"))

        if result.get("ob"):
            st.write("**Order block:**", result["ob"])

        if result.get("fvg"):
            st.write("**Fair Value Gap:**", result["fvg"])

        if result["signal"] in ["BUY", "SELL"]:
            st.success("Potential setup — verify on broker chart.")

            st.metric("Entry", f"{result['entry']:.5f}")
            st.metric("Stop Loss", f"{result['sl']:.5f}")
            st.metric("Take Profit (3R)", f"{result['tp']:.5f}")

            st.warning(
                "This is a proposed analysis level, not an order. "
                "Check current spread, execution price and stop distance."
            )


# =========================================================
# DAILY HISTORY
# =========================================================

with tab3:
    st.subheader("Daily Market Diary")

    history = load_csv(HISTORY_FILE)

    if history.empty:
        st.info(
            "No daily history yet. Keep the app open and allow "
            "the scanner to collect its first records."
        )

    else:
        history["Date"] = history["Date"].astype(str)

        available_dates = sorted(
            history["Date"].dropna().unique(),
            reverse=True
        )

        chosen_date = st.selectbox(
            "Choose trading day",
            available_dates
        )

        daily = history[
            history["Date"] == chosen_date
        ]

        st.write(
            f"Market records for {chosen_date}"
        )

        st.dataframe(
            daily,
            use_container_width=True,
            hide_index=True
        )

        st.divider()
        st.subheader("Weekly Market History")

        history["Date"] = pd.to_datetime(
            history["Date"],
            errors="coerce"
        )

        latest = history["Date"].max()

        if pd.notna(latest):
            week_start = (
                latest - pd.Timedelta(days=latest.weekday())
            )

            weekly = history[
                (history["Date"] >= week_start)
                & (history["Date"] <= latest)
            ]

            weekly_summary = (
                weekly.groupby(["Date", "Signal"])
                .size()
                .unstack(fill_value=0)
            )

            st.dataframe(
                weekly_summary,
                use_container_width=True
            )

            st.write("**Weekly records:**", len(weekly))

        st.divider()
        st.subheader("Signal Change History")

        signals = load_csv(SIGNAL_FILE)

        if not signals.empty:
            st.dataframe(
                signals.tail(100),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No signal changes recorded yet.")

        st.download_button(
            "Download daily history CSV",
            history.to_csv(index=False),
            file_name="lopez_daily_history.csv",
            mime="text/csv"
        )


# =========================================================
# NEWS CENTRE
# =========================================================

with tab4:
    st.subheader("Economic News Centre")

    if st.button("Refresh news"):
        get_news.clear()

    articles = get_news()

    if not articles:
        st.warning("News unavailable. Try again later.")

    else:
        st.write(
            f"{len(articles)} news articles available."
        )

        for article in articles:
            with st.container(border=True):
                st.write(f"**{article['title']}**")
                st.caption(article["published"])
                st.write(article["impact"])

                if article["link"]:
                    st.markdown(
                        f"[Read article]({article['link']})"
                    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "LOPEZ FX AI | Daily tracking prototype | "
    "5-minute refresh while open | Analysis only"
)

