
import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from datetime import datetime, timezone

from forex_ai import analyze_market


st.set_page_config(
    page_title="Market Mechanics AI",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Market Mechanics AI")
st.caption(
    "Market structure • SMC • Technical indicators • "
    "Liquidity • Interactive charts"
)

st.info(
    "Educational analysis only. Yahoo Finance data may be delayed or "
    "unavailable. This app does not execute trades or guarantee outcomes."
)

SYMBOLS = {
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
    "XAU/USD (Gold)": "GC=F",
    "BTC/USD": "BTC-USD",
}

with st.sidebar:
    st.header("Market settings")

    symbol_label = st.selectbox(
        "Choose market",
        list(SYMBOLS.keys()),
        index=0,
    )
    symbol = SYMBOLS[symbol_label]

    interval_label = st.selectbox(
        "Candle timeframe",
        ["5m", "15m", "30m", "1h", "1d"],
        index=1,
    )

    period_options = (
        ["5d", "1mo"]
        if interval_label in ["5m", "15m", "30m", "1h"]
        else ["1mo", "3mo", "6mo", "1y", "2y"]
    )

    period = st.selectbox(
        "History",
        period_options,
        index=0,
    )

    candles_to_show = st.slider(
        "Candles displayed",
        min_value=30,
        max_value=300,
        value=120,
        step=10,
    )

    show_emas = st.checkbox("Show EMA 20/50/200", value=True)
    show_sr = st.checkbox("Show support/resistance", value=True)
    show_fvgs = st.checkbox("Show recent FVG zones", value=True)
    show_order_blocks = st.checkbox(
        "Show order-block candidates", value=True
    )

    refresh = st.button("🔄 Refresh market data", use_container_width=True)


@st.cache_data(ttl=60, show_spinner=False)
def load_market_data(ticker, selected_period, selected_interval, refresh_key):
    # refresh_key changes when the user clicks Refresh.
    frame = yf.download(
        ticker,
        period=selected_period,
        interval=selected_interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if frame is None or frame.empty:
        return pd.DataFrame()

    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)

    frame.columns = [str(c).lower() for c in frame.columns]
    needed = ["open", "high", "low", "close"]

    if not all(c in frame.columns for c in needed):
        return pd.DataFrame()

    return frame.dropna(subset=needed)


if refresh:
    load_market_data.clear()

try:
    market_data = load_market_data(
        symbol,
        period,
        interval_label,
        int(refresh),
    )
except Exception as exc:
    st.error(f"Could not retrieve market data: {exc}")
    st.stop()

if market_data.empty:
    st.error(
        "No candles were returned. Yahoo Finance may be temporarily "
        "unavailable for this symbol or timeframe. Try another market "
        "or timeframe."
    )
    st.stop()

if len(market_data) < 30:
    st.warning(
        f"Only {len(market_data)} candles are available. "
        "At least 30 are needed for the analysis."
    )
    st.stop()

try:
    result = analyze_market(market_data)
except Exception as exc:
    st.error(f"Analysis could not be completed: {exc}")
    st.stop()

chart_data = result["data"].tail(candles_to_show).copy()

last_timestamp = chart_data.index[-1]
if getattr(last_timestamp, "tzinfo", None) is None:
    last_timestamp_text = str(last_timestamp)
else:
    last_timestamp_text = last_timestamp.strftime("%Y-%m-%d %H:%M:%S %Z")

st.caption(
    f"Source: Yahoo Finance | Symbol: {symbol} | "
    f"Latest candle timestamp: {last_timestamp_text}"
)
st.caption(
    "The timestamp is the candle time, not a guarantee that the quote is live."
)

# Overview
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Latest close",
    f"{result['price']:.5f}",
)
col2.metric(
    "Market conditions",
    result["bias"],
)
col3.metric(
    "RSI (14)",
    f"{result['rsi']:.2f}",
)
col4.metric(
    "ATR (14)",
    f"{result['atr']:.5f}",
)

st.subheader("Interactive candlestick chart")

fig = go.Figure()

fig.add_trace(
    go.Candlestick(
        x=chart_data.index,
        open=chart_data["open"],
        high=chart_data["high"],
        low=chart_data["low"],
        close=chart_data["close"],
        name=symbol_label,
    )
)

if show_emas:
    for column, color in [
        ("ema20", "orange"),
        ("ema50", "royalblue"),
        ("ema200", "purple"),
    ]:
        if column in chart_data:
            fig.add_trace(
                go.Scatter(
                    x=chart_data.index,
                    y=chart_data[column],
                    mode="lines",
                    name=column.upper(),
                    line=dict(width=1.3, color=color),
                )
            )

if show_sr:
    fig.add_hline(
        y=result["support"],
        line_dash="dash",
        line_color="green",
        annotation_text="Recent support",
    )
    fig.add_hline(
        y=result["resistance"],
        line_dash="dash",
        line_color="red",
        annotation_text="Recent resistance",
    )

if show_fvgs:
    for gap in result["fvgs"]:
        if gap["index"] in chart_data.index:
            start = gap["index"]
        else:
            start = chart_data.index[0]

        fig.add_shape(
            type="rect",
            x0=start,
            x1=chart_data.index[-1],
            y0=gap["lower"],
            y1=gap["upper"],
            line=dict(width=0),
            fillcolor=(
                "rgba(0,180,80,0.14)"
                if gap["type"] == "Bullish FVG"
                else "rgba(230,50,50,0.14)"
            ),
            layer="below",
        )

if show_order_blocks:
    for block in result["order_blocks"]:
        if block["index"] not in chart_data.index:
            continue

        fig.add_shape(
            type="rect",
            x0=block["index"],
            x1=chart_data.index[-1],
            y0=block["lower"],
            y1=block["upper"],
            line=dict(width=1, dash="dot"),
            fillcolor=(
                "rgba(0,180,80,0.08)"
                if block["type"].startswith("Bullish")
                else "rgba(230,50,50,0.08)"
            ),
            layer="below",
        )

fig.update_layout(
    height=620,
    xaxis_rangeslider_visible=False,
    template="plotly_dark",
    margin=dict(l=10, r=10, t=35, b=10),
    legend=dict(orientation="h", y=1.02),
    hovermode="x unified",
)

st.plotly_chart(fig, use_container_width=True)

# Market interpretation
left, right = st.columns(2)

with left:
    st.subheader("Trend and confluence")
    st.write(f"**Overall conditions:** {result['bias']}")
    st.write(
        f"**Descriptive confluence score:** "
        f"{result['confluence_score']}/100"
    )
    st.caption(
        "This score measures agreement among three simple trend checks. "
        "It is not a probability of a profitable trade."
    )

    for item in result["observations"]:
        st.write(f"• {item}")

    st.write(f"**RSI interpretation:** {result['rsi_state']}")
    st.write(f"**MACD:** {result['macd']:.6f}")
    st.write(f"**MACD signal:** {result['macd_signal']:.6f}")

with right:
    st.subheader("Key price levels")
    st.write(f"**Recent support:** {result['support']:.5f}")
    st.write(f"**Recent resistance:** {result['resistance']:.5f}")

    st.write("**Liquidity levels**")
    if result["liquidity"]["levels"]:
        for item in result["liquidity"]["levels"][-8:]:
            st.write(f"• {item['type']}: {item['price']:.5f}")
    else:
        st.write("No clear equal-high/equal-low levels detected.")

    st.write("**Possible liquidity sweeps**")
    if result["liquidity"]["sweeps"]:
        for item in result["liquidity"]["sweeps"]:
            st.write(f"• {item['type']} near {item['level']:.5f}")
    else:
        st.write("No sweep detected in the latest candle.")

st.subheader("Market structure events")
events = result["structure_events"]

if events.empty:
    st.write("No recent BOS or CHoCH events detected.")
else:
    st.dataframe(
        events.rename(
            columns={
                "close": "Closing price",
                "structure_event": "Structure event",
            }
        ),
        use_container_width=True,
    )

st.subheader("Fair Value Gaps")
if result["fvgs"]:
    fvg_table = pd.DataFrame(result["fvgs"])
    fvg_table["index"] = fvg_table["index"].astype(str)
    st.dataframe(fvg_table, use_container_width=True)
else:
    st.write("No FVGs detected.")

st.subheader("Order-block candidates")
if result["order_blocks"]:
    ob_table = pd.DataFrame(result["order_blocks"])
    ob_table["index"] = ob_table["index"].astype(str)
    st.dataframe(ob_table, use_container_width=True)
else:
    st.write("No order-block candidates detected.")

with st.expander("View candle data"):
    st.dataframe(chart_data, use_container_width=True)

with st.expander("Data and methodology"):
    st.write(
        "Yahoo Finance is the selected initial data source. Its forex "
        "quotes may be delayed, aggregated, or unavailable. This version "
        "does not connect to a broker, verify order-book liquidity, "
        "identify actual institutional orders, or use a trained AI model."
    )
    st.write(
        "SMC zones and structure events are heuristic estimates from "
        "historical OHLC candles. They may change as more candles arrive."
    )

st.caption(
    "Market Mechanics AI • Educational market research • "
    "Always verify chart data and analysis independently."
)
