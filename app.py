import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

from datetime import datetime, timezone

# ==========================================
# LOPEZ FX AI
# Combined Forex Analysis Terminal
# ==========================================

st.set_page_config(
    page_title="LOPEZ FX AI",
    page_icon="📈",
    layout="wide"
)

st.title("📈 LOPEZ FX AI")
st.caption(
    "AI-assisted market analysis | SMC | "
    "Market Structure | Liquidity | Risk Management"
)

# ==========================================
# MARKET SETTINGS
# ==========================================

MARKETS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "JPY=X",
    "USD/CHF": "CHF=X",
    "AUD/USD": "AUDUSD=X",
    "NZD/USD": "NZDUSD=X",
    "USD/CAD": "CAD=X",
    "EUR/GBP": "EURGBP=X",
    "EUR/JPY": "EURJPY=X",
    "GBP/JPY": "GBPJPY=X",
    "XAU/USD (Gold Futures Proxy)": "GC=F",
    "BTC/USD": "BTC-USD",
    "ETH/USD": "ETH-USD",
    "S&P 500": "^GSPC",
}

TIMEFRAMES = {
    "15 Minutes": ("15m", "60d"),
    "1 Hour": ("1h", "730d"),
    "4 Hours": ("1h", "730d"),
    "1 Day": ("1d", "5y"),
}

# ==========================================
# DATA COLLECTION
# ==========================================

@st.cache_data(ttl=60, show_spinner=False)
def get_data(symbol, interval, period):
    try:
        df = yf.download(
            symbol,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if df is None or df.empty:
            return pd.DataFrame()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.columns = [
            str(col).lower().replace(" ", "_")
            for col in df.columns
        ]

        required = ["open", "high", "low", "close"]

        if not all(col in df.columns for col in required):
            return pd.DataFrame()

        df = df[~df.index.duplicated(keep="last")]
        df = df.sort_index()

        for col in required:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        df = df.dropna(subset=required)

        if "volume" not in df.columns:
            df["volume"] = 0

        return df

    except Exception:
        return pd.DataFrame()


# ==========================================
# TECHNICAL INDICATORS
# ==========================================

def calculate_indicators(df):
    df = df.copy()

    df["ema20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    df["ema50"] = df["close"].ewm(
        span=50, adjust=False
    ).mean()

    df["ema200"] = df["close"].ewm(
        span=200, adjust=False
    ).mean()

    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["rsi"] = 100 - (100 / (1 + rs))

    prev_close = df["close"].shift(1)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1
    ).max(axis=1)

    df["atr"] = tr.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    df["avg_volume"] = df["volume"].rolling(20).mean()

    return df


# ==========================================
# MARKET STRUCTURE
# ==========================================

def analyze_structure(df, window=3):
    df = df.copy()

    df["swing_high"] = False
    df["swing_low"] = False

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()

    for i in range(window, len(df) - window):
        if highs[i] == max(
            highs[i - window:i + window + 1]
        ):
            df.iloc[
                i, df.columns.get_loc("swing_high")
            ] = True

        if lows[i] == min(
            lows[i - window:i + window + 1]
        ):
            df.iloc[
                i, df.columns.get_loc("swing_low")
            ] = True

    # Only confirmed historical pivots are used.
    confirmed_highs = df.loc[
        df["swing_high"], "high"
    ]

    confirmed_lows = df.loc[
        df["swing_low"], "low"
    ]

    last_high = (
        float(confirmed_highs.iloc[-1])
        if not confirmed_highs.empty else None
    )

    last_low = (
        float(confirmed_lows.iloc[-1])
        if not confirmed_lows.empty else None
    )

    close = float(df["close"].iloc[-1])

    bos = "None"
    choch = "None"

    if last_high is not None and close > last_high:
        bos = "Bullish BOS"

    elif last_low is not None and close < last_low:
        bos = "Bearish BOS"

    if len(df) >= 10:
        recent = df.tail(10)

        old_trend = (
            "Bullish"
            if recent["ema20"].iloc[2]
            > recent["ema50"].iloc[2]
            else "Bearish"
        )

        new_trend = (
            "Bullish"
            if recent["ema20"].iloc[-1]
            > recent["ema50"].iloc[-1]
            else "Bearish"
        )

        if old_trend != new_trend:
            choch = "Potential CHoCH: " + new_trend

    return df, {
        "last_swing_high": last_high,
        "last_swing_low": last_low,
        "bos": bos,
        "choch": choch,
    }


# ==========================================
# LIQUIDITY AND FAIR VALUE GAPS
# ==========================================

def find_fvgs(df):
    gaps = []

    if len(df) < 3:
        return gaps

    for i in range(2, len(df)):
        candle = df.iloc[i]
        two_back = df.iloc[i - 2]

        if candle["low"] > two_back["high"]:
            gaps.append({
                "type": "Bullish FVG",
                "low": float(two_back["high"]),
                "high": float(candle["low"]),
                "index": i,
            })

        elif candle["high"] < two_back["low"]:
            gaps.append({
                "type": "Bearish FVG",
                "low": float(candle["high"]),
                "high": float(two_back["low"]),
                "index": i,
            })

    return gaps


def find_order_blocks(df):
    blocks = []

    if len(df) < 10:
        return blocks

    start = max(1, len(df) - 80)

    for i in range(start, len(df) - 1):
        candle = df.iloc[i]
        next_candle = df.iloc[i + 1]

        if candle["close"] < candle["open"]:
            if (
                next_candle["close"] > candle["high"]
                and next_candle["close"] > next_candle["open"]
            ):
                blocks.append({
                    "type": "Potential Bullish Order Block",
                    "low": float(candle["low"]),
                    "high": float(candle["high"]),
                    "index": i,
                })

        elif candle["close"] > candle["open"]:
            if (
                next_candle["close"] < candle["low"]
                and next_candle["close"] < next_candle["open"]
            ):
                blocks.append({
                    "type": "Potential Bearish Order Block",
                    "low": float(candle["low"]),
                    "high": float(candle["high"]),
                    "index": i,
                })

    return blocks


# ==========================================
# SIGNAL ENGINE
# ==========================================

def analyze(df):
    df = calculate_indicators(df)
    df, structure = analyze_structure(df)

    if len(df) < 50:
        return None

    last = df.iloc[-1]

    price = float(last["close"])
    atr = float(last["atr"])
    rsi = float(last["rsi"])

    if not np.isfinite(atr) or atr <= 0:
        return None

    if not np.isfinite(rsi):
        return None

    buy_score = 0
    sell_score = 0
    reasons = []

    # Trend
    if last["ema20"] > last["ema50"]:
        buy_score += 2
        reasons.append("EMA trend is bullish")

    elif last["ema20"] < last["ema50"]:
        sell_score += 2
        reasons.append("EMA trend is bearish")

    # Longer-term trend
    if last["close"] > last["ema200"]:
        buy_score += 1
        reasons.append("Price above EMA 200")

    elif last["close"] < last["ema200"]:
        sell_score += 1
        reasons.append("Price below EMA 200")

    # RSI momentum
    if 50 < rsi < 70:
        buy_score += 1
        reasons.append("Bullish RSI momentum")

    elif 30 < rsi < 50:
        sell_score += 1
        reasons.append("Bearish RSI momentum")

    # Market structure
    if structure["bos"] == "Bullish BOS":
        buy_score += 2
        reasons.append("Bullish structure breakout")

    elif structure["bos"] == "Bearish BOS":
        sell_score += 2
        reasons.append("Bearish structure breakout")

    # Recent FVGs and order blocks
    fvgs = find_fvgs(df)
    blocks = find_order_blocks(df)

    for gap in fvgs[-10:]:
        if gap["low"] <= price <= gap["high"]:
            if gap["type"] == "Bullish FVG":
                buy_score += 1
                reasons.append("Price inside bullish FVG")

            else:
                sell_score += 1
                reasons.append("Price inside bearish FVG")

    for block in blocks[-10:]:
        if block["low"] <= price <= block["high"]:
            if "Bullish" in block["type"]:
                buy_score += 1
                reasons.append("Price inside potential bullish OB")

            else:
                sell_score += 1
                reasons.append("Price inside potential bearish OB")

    if buy_score >= 4 and buy_score >= sell_score + 2:
        signal = "BUY"

    elif sell_score >= 4 and sell_score >= buy_score + 2:
        signal = "SELL"

    else:
        signal = "WAIT"

    # Illustrative volatility-based levels
    if signal == "BUY":
        entry = price
        stop_loss = price - (1.5 * atr)
        take_profit = price + (3.0 * atr)

    elif signal == "SELL":
        entry = price
        stop_loss = price + (1.5 * atr)
        take_profit = price - (3.0 * atr)

    else:
        entry = price
        stop_loss = np.nan
        take_profit = np.nan

    total = buy_score + sell_score

    confidence = (
        round(100 * max(buy_score, sell_score) / total)
        if total > 0 else 0
    )

    confidence = min(confidence, 95)

    return {
        "df": df,
        "price": price,
        "atr": atr,
        "rsi": rsi,
        "signal": signal,
        "buy_score": buy_score,
        "sell_score": sell_score,
        "confidence": confidence,
        "entry": entry,
        "sl": stop_loss,
        "tp": take_profit,
        "reasons": reasons,
        "structure": structure,
        "fvgs": fvgs,
        "blocks": blocks,
    }


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.header("⚙️ Terminal Settings")

market = st.sidebar.selectbox(
    "Select Market",
    list(MARKETS.keys())
)

timeframe = st.sidebar.selectbox(
    "Timeframe",
    list(TIMEFRAMES.keys())
)

risk_percent = st.sidebar.slider(
    "Illustrative risk per trade (%)",
    min_value=0.25,
    max_value=2.0,
    value=1.0,
    step=0.25
)

account_balance = st.sidebar.number_input(
    "Account balance",
    min_value=0.0,
    value=1000.0,
    step=100.0
)

if st.sidebar.button("🔄 Refresh Market Data"):
    st.cache_data.clear()

# ==========================================
# RUN ANALYSIS
# ==========================================

interval, period = TIMEFRAMES[timeframe]

with st.spinner("Downloading and analyzing market data..."):
    data = get_data(
        MARKETS[market],
        interval,
        period
    )

if data.empty:
    st.error(
        "No market data returned. Check your connection, "
        "ticker availability, and Yahoo Finance limits."
    )
    st.stop()

if timeframe == "4 Hours":
    data = data.resample("4h").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna(subset=["open", "high", "low", "close"])

result = analyze(data)

if result is None:
    st.error("Not enough valid data to analyze this market.")
    st.stop()

df = result["df"]

# ==========================================
# DATA FRESHNESS
# ==========================================

latest_time = pd.Timestamp(df.index[-1])

if latest_time.tzinfo is None:
    latest_time = latest_time.tz_localize("UTC")
else:
    latest_time = latest_time.tz_convert("UTC")

now = pd.Timestamp.now(tz="UTC")

age_minutes = max(
    0,
    (now - latest_time).total_seconds() / 60
)

st.caption(
    f"Last candle: {latest_time.strftime('%Y-%m-%d %H:%M UTC')} "
    f"| Candle age: {age_minutes:.0f} minutes "
    "| Data provider: Yahoo Finance"
)

if age_minutes > 180:
    st.warning(
        "Market data may be stale. Verify prices with your broker."
    )

# ==========================================
# DASHBOARD METRICS
# ==========================================

c1, c2, c3, c4 = st.columns(4)

c1.metric("Market", market)
c2.metric("Current Price", f"{result['price']:.5f}")
c3.metric("AI Signal", result["signal"])
c4.metric("Setup Score", f"{result['confidence']}%")

st.progress(result["confidence"] / 100)

st.caption(
    "Setup score measures agreement among selected indicators. "
    "It is NOT a statistically calibrated probability of profit."
)

# ==========================================
# TRADE PLAN
# ==========================================

st.subheader("🎯 Trade Setup")

a, b, c = st.columns(3)

a.metric(
    "Entry Reference",
    f"{result['entry']:.5f}"
)

if result["signal"] != "WAIT":
    b.metric("Stop Loss", f"{result['sl']:.5f}")
    c.metric("Take Profit", f"{result['tp']:.5f}")

    risk_distance = abs(result["entry"] - result["sl"])

    if risk_distance > 0:
        reward_distance = abs(
            result["tp"] - result["entry"]
        )

        rr = reward_distance / risk_distance

        st.write(f"**Planned reward-to-risk:** 1:{rr:.2f}")

        risk_cash = account_balance * risk_percent / 100

        st.write(
            f"**Illustrative risk budget:** {risk_cash:.2f} "
            "account-currency units"
        )

        st.caption(
            "Position size depends on the instrument, contract size, "
            "pip value, account currency, and broker specifications. "
            "This script does not calculate executable lot sizes."
        )
else:
    st.info(
        "No sufficiently aligned setup. Wait for more confirmation."
    )

# ==========================================
# ANALYSIS REASONS
# ==========================================

st.subheader("🧠 AI Analysis")

if result["reasons"]:
    for reason in dict.fromkeys(result["reasons"]):
        st.write(f"• {reason}")
else:
    st.write("No strong indicator confirmation.")

structure = result["structure"]

st.write(f"**Market Structure:** {structure['bos']}")
st.write(f"**Potential CHoCH:** {structure['choch']}")

if structure["last_swing_high"] is not None:
    st.write(
        f"**Last swing high:** "
        f"{structure['last_swing_high']:.5f}"
    )

if structure["last_swing_low"] is not None:
    st.write(
        f"**Last swing low:** "
        f"{structure['last_swing_low']:.5f}"
    )

# ==========================================
# INTERACTIVE PRICE CHART
# ==========================================

st.subheader("📊 Interactive Trading Chart")

chart_df = df.tail(200)

fig = go.Figure()

fig.add_trace(go.Candlestick(
    x=chart_df.index,
    open=chart_df["open"],
    high=chart_df["high"],
    low=chart_df["low"],
    close=chart_df["close"],
    name="Candles"
))

fig.add_trace(go.Scatter(
    x=chart_df.index,
    y=chart_df["ema20"],
    name="EMA 20",
    line=dict(width=1.5)
))

fig.add_trace(go.Scatter(
    x=chart_df.index,
    y=chart_df["ema50"],
    name="EMA 50",
    line=dict(width=1.5)
))

fig.add_trace(go.Scatter(
    x=chart_df.index,
    y=chart_df["ema200"],
    name="EMA 200",
    line=dict(width=1)
))

if result["signal"] != "WAIT":
    fig.add_hline(
        y=result["entry"],
        annotation_text="Entry reference"
    )

    fig.add_hline(
        y=result["sl"],
        annotation_text="Stop loss"
    )

    fig.add_hline(
        y=result["tp"],
        annotation_text="Take profit"
    )

fig.update_layout(
    height=650,
    xaxis_rangeslider_visible=False,
    template="plotly_dark",
    legend=dict(orientation="h"),
    margin=dict(l=10, r=10, t=30, b=10)
)

st.plotly_chart(fig, use_container_width=True)

# ==========================================
# FAIR VALUE GAP TABLE
# ==========================================

st.subheader("🟦 Fair Value Gaps")

if result["fvgs"]:
    fvg_df = pd.DataFrame(result["fvgs"][-15:])

    fvg_df["low"] = fvg_df["low"].round(5)
    fvg_df["high"] = fvg_df["high"].round(5)

    st.dataframe(
        fvg_df[["type", "low", "high"]],
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("No fair value gaps identified.")

# ==========================================
# ORDER BLOCK TABLE
# ==========================================

st.subheader("🟨 Potential Order Blocks")

if result["blocks"]:
    ob_df = pd.DataFrame(result["blocks"][-15:])

    ob_df["low"] = ob_df["low"].round(5)
    ob_df["high"] = ob_df["high"].round(5)

    st.dataframe(
        ob_df[["type", "low", "high"]],
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("No potential order blocks identified.")

# ==========================================
# RSI PANEL
# ==========================================

st.subheader("📉 RSI Momentum")

rsi_fig = go.Figure()

rsi_fig.add_trace(go.Scatter(
    x=chart_df.index,
    y=chart_df["rsi"],
    name="RSI",
    line=dict(width=2)
))

rsi_fig.add_hline(y=70, line_dash="dash")
rsi_fig.add_hline(y=50, line_dash="dot")
rsi_fig.add_hline(y=30, line_dash="dash")

rsi_fig.update_layout(
    height=280,
    yaxis=dict(range=[0, 100]),
    template="plotly_dark",
    xaxis_rangeslider_visible=False
)

st.plotly_chart(rsi_fig, use_container_width=True)

# ==========================================
# DATA TABLE
# ==========================================

with st.expander("View Recent Market Data"):
    st.dataframe(
        df.tail(50).sort_index(ascending=False),
        use_container_width=True
    )

# ==========================================
# DISCLAIMER
# ==========================================

st.divider()

st.caption(
    "LOPEZ FX AI is an experimental market-analysis tool. "
    "Signals are heuristic, not validated trading probabilities. "
    "Yahoo Finance data can be delayed, incomplete, or different "
    "from broker prices. SMC zones are approximate and require "
    "testing. No orders are placed by this application. "
    "Backtest and paper-trade before considering live use."
)

st.caption(
    "Last analysis generated: "
    + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
)

