
import streamlit as st
import yfinance as yf
import pandas as pd
from datetime import datetime, timezone

st.set_page_config(
    page_title="LOPEZ FX AI",
    page_icon="📈",
    layout="wide"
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
    "XAUUSD": "GC=F"
}

st.title("📈 LOPEZ FX AI")
st.caption("Your personal market analysis assistant")

st.warning(
    "Analysis tool only. Market data may be delayed or unavailable. "
    "XAUUSD uses gold futures (GC=F) as a proxy, not spot gold."
)

@st.cache_data(ttl=300)
def get_data(symbol):
    data = yf.download(
        symbol,
        period="5d",
        interval="15m",
        progress=False,
        auto_adjust=True
    )
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data.dropna()

def analyze(symbol):
    data = get_data(symbol)

    if data.empty or len(data) < 50:
        return None

    data = data.copy()
    data["EMA20"] = data["Close"].ewm(span=20).mean()
    data["EMA50"] = data["Close"].ewm(span=50).mean()

    change = data["Close"].diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    data["RSI"] = 100 - (100 / (1 + rs))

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
    atr = float(last["ATR"])

    if pd.isna(rsi) or pd.isna(atr) or atr <= 0:
        return None

    if ema20 > ema50 and rsi > 50 and rsi < 70:
        signal = "BUY"
        sl = price - 1.5 * atr
        tp1 = price + 1.5 * atr
        tp2 = price + 2 * atr
    elif ema20 < ema50 and rsi < 50 and rsi > 30:
        signal = "SELL"
        sl = price + 1.5 * atr
        tp1 = price - 1.5 * atr
        tp2 = price - 2 * atr
    else:
        signal = "WAIT"
        sl = None
        tp1 = None
        tp2 = None

    age_hours = (
        datetime.now(timezone.utc)
        - data.index[-1].to_pydatetime().replace(tzinfo=timezone.utc)
    ).total_seconds() / 3600

    status = "FRESH" if age_hours <= 2 else "OLD DATA"

    return {
        "signal": signal,
        "price": price,
        "rsi": rsi,
        "ema20": ema20,
        "ema50": ema50,
        "entry": price,
        "stop_loss": sl,
        "tp1": tp1,
        "tp2": tp2,
        "age": age_hours,
        "status": status,
        "chart": data
    }

tab1, tab2, tab3 = st.tabs(
    ["💬 AI CHAT", "📊 TRADING TERMINAL", "📰 NEWS CENTRE"]
)

with tab1:
    st.subheader("Chat with LOPEZ FX AI")
    st.write("Ask about forex, indicators, risk management or market analysis.")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hello! Welcome to LOPEZ FX AI. Ask me about the markets."
            }
        ]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask LOPEZ FX AI anything...")

    if question:
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        answer = (
            "I'm your LOPEZ FX assistant. I can explain forex concepts, "
            "technical indicators and risk management. For a market scan, "
            "open the Trading Terminal tab. This first version does not yet "
            "have a connected language model, so my chat replies are limited."
        )

        if "risk" in question.lower():
            answer = (
                "Risk management matters. Consider risking only a small "
                "amount per trade, always use a stop loss, and test strategies "
                "on a demo account first."
            )
        elif "rsi" in question.lower():
            answer = (
                "RSI measures momentum. Readings above 70 are often called "
                "overbought and below 30 oversold. RSI should not be used alone."
            )
        elif "ema" in question.lower():
            answer = (
                "EMA is a moving average that gives more weight to recent prices. "
                "Traders sometimes use EMA20 and EMA50 to study market direction."
            )

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )
        st.rerun()

with tab2:
    st.subheader("Market Scanner")

    selected = st.selectbox("Choose a market", list(MARKETS.keys()))

    if st.button("🔍 ANALYZE MARKET", use_container_width=True):
        with st.spinner("Analyzing market data..."):
            result = analyze(MARKETS[selected])

        if result is None:
            st.error("Market data unavailable. Please try again later.")
        else:
            st.session_state["last_result"] = result
            st.session_state["last_market"] = selected

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        market = st.session_state["last_market"]

        st.subheader(market)
        st.metric("Signal", result["signal"])
        st.metric("Latest price", f'{result["price"]:.5f}')
        st.metric("RSI", f'{result["rsi"]:.2f}')

        if result["status"] == "FRESH":
            st.success(f'Data status: {result["status"]}')
        else:
            st.error(
                f'Data status: {result["status"]} '
                f'({result["age"]:.1f} hours old)'
            )

        if result["signal"] != "WAIT":
            st.write(f'**Entry:** {result["entry"]:.5f}')
            st.write(f'**Stop Loss:** {result["stop_loss"]:.5f}')
            st.write(f'**Take Profit 1:** {result["tp1"]:.5f}')
            st.write(f'**Take Profit 2:** {result["tp2"]:.5f}')
        else:
            st.info("No clear signal from these indicators.")

        st.line_chart(
            result["chart"][["Close", "EMA20", "EMA50"]]
        )

    st.divider()
    st.subheader("Scan all 14 markets")

    if st.button("🚀 SCAN ALL MARKETS", use_container_width=True):
        rows = []
        progress = st.progress(0)

        for i, (name, symbol) in enumerate(MARKETS.items()):
            result = analyze(symbol)

            if result:
                rows.append({
                    "Market": name,
                    "Signal": result["signal"],
                    "Price": result["price"],
                    "RSI": round(result["rsi"], 2),
                    "Data status": result["status"],
                    "Age (hours)": round(result["age"], 1)
                })

            progress.progress((i + 1) / len(MARKETS))

        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.error("No market data was returned.")

with tab3:
    st.subheader("Economic News Centre")
    st.info(
        "News calendar integration is the next development stage. "
        "No live news warnings are being generated yet."
    )
    st.write("The next update will add economic events and high-impact warnings.")

st.divider()
st.caption(
    "LOPEZ FX AI | Educational analysis only. "
    "Signals are not guarantees. Verify prices and use a demo account."
)
