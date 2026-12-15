import streamlit as st
import yfinance as yf
import pandas as pd
from datetime import datetime, timezone

# LOPEZ FX AI — educational market-analysis demo.
# Signals are indicator summaries, not guaranteed predictions or financial advice.

st.set_page_config(
    page_title="LOPEZ FX AI",
    page_icon="📈",
    layout="wide",
)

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
    "XAUUSD (Gold futures)": "GC=F",
}


@st.cache_data(ttl=300)
def get_data(symbol):
    """Fetch recent market candles. Cache results for five minutes."""
    data = yf.download(
        symbol,
        period="5d",
        interval="15m",
        progress=False,
        auto_adjust=True,
        threads=False,
    )
    if data is None or data.empty:
        return pd.DataFrame()

    # yfinance may return multi-level columns for some symbols.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = {"Close", "High", "Low"}
    if not required.issubset(set(data.columns)):
        return pd.DataFrame()

    return data.dropna(subset=["Close", "High", "Low"]).copy()


def analyze(symbol):
    data = get_data(symbol)
    if data.empty or len(data) < 50:
        return None

    data["EMA20"] = data["Close"].ewm(span=20, adjust=False).mean()
    data["EMA50"] = data["Close"].ewm(span=50, adjust=False).mean()

    change = data["Close"].diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean().replace(0, float("nan"))
    rs = avg_gain / avg_loss
    data["RSI"] = 100 - (100 / (1 + rs))
    data["RSI"] = data["RSI"].fillna(50)

    high_low = data["High"] - data["Low"]
    high_close = (data["High"] - data["Close"].shift()).abs()
    low_close = (data["Low"] - data["Close"].shift()).abs()
    true_range = pd.concat(
        [high_low, high_close, low_close], axis=1
    ).max(axis=1)
    data["ATR"] = true_range.rolling(14).mean()

    last = data.iloc[-1]
    price = float(last["Close"])
    ema20 = float(last["EMA20"])
    ema50 = float(last["EMA50"])
    rsi = float(last["RSI"])
    atr_value = last["ATR"]

    if pd.isna(atr_value) or float(atr_value) <= 0:
        atr = price * 0.001
    else:
        atr = float(atr_value)

    if ema20 > ema50 and price > ema20:
        trend = "BULLISH"
    elif ema20 < ema50 and price < ema20:
        trend = "BEARISH"
    else:
        trend = "SIDEWAYS"

    if rsi >= 70:
        rsi_status = "OVERBOUGHT"
    elif rsi <= 30:
        rsi_status = "OVERSOLD"
    elif rsi > 50:
        rsi_status = "BULLISH MOMENTUM"
    elif rsi < 50:
        rsi_status = "BEARISH MOMENTUM"
    else:
        rsi_status = "NEUTRAL"

    recent = data.tail(20)
    support = float(recent["Low"].min())
    resistance = float(recent["High"].max())

    if ema20 > ema50 and 50 < rsi < 70:
        signal = "BUY"
        sl = price - 1.5 * atr
        tp1 = price + 1.5 * atr
        tp2 = price + 2 * atr
    elif ema20 < ema50 and 30 < rsi < 50:
        signal = "SELL"
        sl = price + 1.5 * atr
        tp1 = price - 1.5 * atr
        tp2 = price - 2 * atr
    else:
        signal = "WAIT"
        sl = tp1 = tp2 = None

    score = 0
    if ema20 > ema50 and signal == "BUY":
        score += 1
    if ema20 < ema50 and signal == "SELL":
        score += 1
    if signal == "BUY" and price > ema20:
        score += 1
    if signal == "SELL" and price < ema20:
        score += 1
    if signal == "BUY" and 55 < rsi < 70:
        score += 1
    if signal == "SELL" and 30 < rsi <= 45:
        score += 1

    if signal == "WAIT":
        strength = "NO CLEAR SIGNAL"
    elif score >= 3:
        strength = "STRONG"
    elif score == 2:
        strength = "MEDIUM"
    else:
        strength = "WEAK"

    reasons = [
        "Trend: " + trend,
        "RSI: " + rsi_status,
        (
            "EMA20 is above EMA50"
            if ema20 > ema50
            else "EMA20 is below EMA50"
            if ema20 < ema50
            else "EMAs are close together"
        ),
    ]

    if signal == "BUY":
        explanation = "BUY setup: bullish EMA direction and RSI conditions agree."
    elif signal == "SELL":
        explanation = "SELL setup: bearish EMA direction and RSI conditions agree."
    else:
        explanation = "WAIT: the indicators do not show a clear setup."

    # Normalize the candle timestamp and current time to UTC before comparing.
    last_time = pd.Timestamp(data.index[-1])
    if last_time.tzinfo is None:
        last_time = last_time.tz_localize("UTC")
    else:
        last_time = last_time.tz_convert("UTC")

    now = pd.Timestamp.now(tz="UTC")
    raw_age_hours = (now - last_time).total_seconds() / 3600

if raw_age_hours < 0:
    age_hours = abs(raw_age_hours)
    status = "INVALID FUTURE TIMESTAMP"
else:
    age_hours = raw_age_hours
    status = "FRESH" if age_hours <= 2 else "OLD DATA"

    chart_data = data[["Close", "EMA20", "EMA50"]].tail(100).copy()
    chart_data.index = pd.to_datetime(chart_data.index)

    return {
        "signal": signal,
        "price": price,
        "rsi": rsi,
        "rsi_status": rsi_status,
        "trend": trend,
        "support": support,
        "resistance": resistance,
        "strength": strength,
        "explanation": explanation,
        "reasons": reasons,
        "entry": price if signal != "WAIT" else None,
        "stop_loss": sl,
        "tp1": tp1,
        "tp2": tp2,
        "age": age_hours,
        "status": status,
        "chart": chart_data,
    }


st.title("📈 LOPEZ FX AI")
st.caption("Your educational market-analysis assistant")
st.warning(
    "Educational analysis only. Market data may be delayed. "
    "Signals are not guarantees; verify prices and use a demo account."
)

tab1, tab2, tab3 = st.tabs(
    ["💬 AI CHAT", "📊 TRADING TERMINAL", "📰 NEWS CENTRE"]
)

with tab1:
    st.subheader("Chat with LOPEZ FX AI")
    st.write("Ask about forex concepts, indicators, risk management, or market analysis.")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hello! Welcome to LOPEZ FX AI. Ask me about markets.",
            }
        ]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask LOPEZ FX AI anything...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        q = question.lower()

        if "risk" in q or "stop loss" in q:
            answer = (
                "Risk management means deciding in advance how much you can afford "
                "to lose, using a stop-loss where appropriate, and practising on a "
                "demo account. No indicator can guarantee a result."
            )
        elif "rsi" in q:
            answer = (
                "RSI measures recent momentum. Values above 70 are often described "
                "as overbought and values below 30 as oversold, but these levels "
                "are not automatic buy or sell signals."
            )
        elif "ema" in q:
            answer = (
                "An EMA gives more weight to recent prices. Traders sometimes use "
                "EMA20 and EMA50 to study short- and longer-term direction."
            )
        elif "trend" in q or "market" in q:
            answer = (
                "Use the Trading Terminal to inspect the selected market's trend, "
                "RSI, support and resistance. These are indicators, not predictions."
            )
        else:
            answer = (
                "I can explain forex concepts, EMA and RSI indicators, chart readings, "
                "and risk management. The Trading Terminal can scan the listed markets."
            )

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()

with tab2:
    st.subheader("Market Scanner")
    selected = st.selectbox("Choose a market", list(MARKETS.keys()))

    if st.button("🔎 ANALYZE MARKET", use_container_width=True):
        with st.spinner("Analyzing market data..."):
            result = analyze(MARKETS[selected])
        if result is None:
            st.error("Market data unavailable. Try again later.")
        else:
            st.session_state["last_result"] = result
            st.session_state["last_market"] = selected

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        market = st.session_state["last_market"]
        st.subheader(market)

        col1, col2, col3 = st.columns(3)
        col1.metric("SIGNAL", result["signal"])
        col2.metric("LATEST PRICE", f'{result["price"]:.5f}')
        col3.metric("RSI", f'{result["rsi"]:.2f}')

        st.write("### Market direction")
        st.write(result["trend"])
        st.write("### RSI interpretation")
        st.write(result["rsi_status"])
        st.write("### Signal strength")
        st.write(result["strength"])
        st.write("### Support and resistance")
        st.write(f'Support: {result["support"]:.5f}')
        st.write(f'Resistance: {result["resistance"]:.5f}')
        st.write("### Why this signal?")
        st.info(result["explanation"])
        for reason in result["reasons"]:
            st.write("• " + reason)

        if result["status"] == "FRESH":
            st.success(f'Data status: FRESH ({result["age"]:.2f} hours old)')
        else:
            st.warning(f'Data status: OLD DATA ({result["age"]:.2f} hours old)')

        if result["signal"] != "WAIT":
            st.write(f'**Indicative entry:** {result["entry"]:.5f}')
            st.write(f'**Illustrative stop loss:** {result["stop_loss"]:.5f}')
            st.write(f'**Illustrative target 1:** {result["tp1"]:.5f}')
            st.write(f'**Illustrative target 2:** {result["tp2"]:.5f}')
        else:
            st.info("No clear entry. Waiting is safer than forcing a trade.")

        st.line_chart(result["chart"])

    st.divider()
    st.subheader("Scan all 14 markets")
    if st.button("🔎 SCAN ALL MARKETS", use_container_width=True):
        rows = []
        progress = st.progress(0)
        market_items = list(MARKETS.items())

        for i, (name, symbol) in enumerate(market_items):
            result = analyze(symbol)
            if result:
                rows.append(
                    {
                        "Market": name,
                        "Signal": result["signal"],
                        "Trend": result["trend"],
                        "Price": result["price"],
                        "RSI": round(result["rsi"], 2),
                        "RSI Status": result["rsi_status"],
                        "Strength": result["strength"],
                        "Support": result["support"],
                        "Resistance": result["resistance"],
                        "Data": result["status"],
                    }
                )
            progress.progress((i + 1) / len(market_items))

        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.error("No market data was returned.")

with tab3:
    st.subheader("Economic News Centre")
    st.info(
        "Live news integration is not connected yet. "
        "This section does not currently provide live news alerts."
    )

st.divider()
st.caption(
    "LOPEZ FX AI | Educational analysis only. "
    "Signals are not guarantees. Verify prices and practise with a demo account."
)
