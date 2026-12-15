
import streamlit as st
import yfinance as yf
import pandas as pd
import feedparser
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

NEWS_URL = "https://www.myfxbook.com/rss/latest-forex-news"

st.title("📈 LOPEZ FX AI")
st.caption("Your personal market analysis assistant")

st.warning(
    "Educational analysis only. Market data may be delayed. "
    "XAUUSD uses gold futures (GC=F), not spot gold."
)


# -----------------------------
# MARKET DATA
# -----------------------------

@st.cache_data(ttl=300)
def get_data(symbol):
    try:
        data = yf.download(
            symbol,
            period="5d",
            interval="15m",
            progress=False,
            auto_adjust=True
        )

        if data.empty:
            return pd.DataFrame()

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        return data.dropna()

    except Exception:
        return pd.DataFrame()


# -----------------------------
# MARKET ANALYSIS
# -----------------------------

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
    data["RSI"] = data["RSI"].fillna(50)

    data.loc[avg_loss == 0, "RSI"] = 100
    data.loc[avg_gain == 0, "RSI"] = 0

    data.loc[
        (avg_gain == 0) & (avg_loss == 0),
        "RSI"
    ] = 50

    high_low = data["High"] - data["Low"]

    high_close = (
        data["High"] - data["Close"].shift()
    ).abs()

    low_close = (
        data["Low"] - data["Close"].shift()
    ).abs()

    true_range = pd.concat(
        [high_low, high_close, low_close],
        axis=1
    ).max(axis=1)

    data["ATR"] = true_range.rolling(14).mean()

    last = data.iloc[-1]

    price = float(last["Close"])
    ema20 = float(last["EMA20"])
    ema50 = float(last["EMA50"])
    rsi = float(last["RSI"])
    atr = float(last["ATR"])

    if pd.isna(atr) or atr <= 0:
        return None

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
        sl = None
        tp1 = None
        tp2 = None

    score = 0

    if ema20 > ema50 and signal == "BUY":
        score += 1

    if ema20 < ema50 and signal == "SELL":
        score += 1

    if signal == "BUY" and price > ema20:
        score += 1

    if signal == "SELL" and price < ema20:
        score += 1

    if signal == "BUY" and 55 <= rsi < 70:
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
        )
    ]

    if signal == "BUY":
        explanation = (
            "BUY because bullish EMA direction "
            "and RSI conditions agree."
        )

    elif signal == "SELL":
        explanation = (
            "SELL because bearish EMA direction "
            "and RSI conditions agree."
        )

    else:
        explanation = (
            "WAIT because the indicators do not "
            "show a clear entry."
        )

    last_time = pd.Timestamp(data.index[-1])

    if last_time.tzinfo is None:
        last_time = last_time.tz_localize("UTC")
    else:
        last_time = last_time.tz_convert("UTC")

    now = pd.Timestamp.now(tz="UTC")

    raw_age_hours = (
        now - last_time
    ).total_seconds() / 3600

    if raw_age_hours < 0:
        age_hours = abs(raw_age_hours)
        status = "INVALID FUTURE TIMESTAMP"

    else:
        age_hours = raw_age_hours
        status = (
            "FRESH"
            if age_hours <= 2
            else "OLD DATA"
        )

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
        "entry": price,
        "stop_loss": sl,
        "tp1": tp1,
        "tp2": tp2,
        "age": age_hours,
        "status": status,
        "chart": data
    }


# -----------------------------
# NEWS FEED
# -----------------------------

@st.cache_data(ttl=300)
def get_forex_news():

    try:
        feed = feedparser.parse(NEWS_URL)

        articles = []

        for item in feed.entries[:20]:

            articles.append({
                "title": item.get("title", "Untitled"),
                "summary": item.get("summary", ""),
                "link": item.get("link", ""),
                "published": item.get("published", "")
            })

        return articles

    except Exception:
        return []


# -----------------------------
# APP TABS
# -----------------------------

tab1, tab2, tab3 = st.tabs(
    [
        "💬 AI CHAT",
        "📊 TRADING TERMINAL",
        "📰 NEWS CENTRE"
    ]
)


# -----------------------------
# AI CHAT
# -----------------------------

with tab1:

    st.subheader("Chat with LOPEZ FX AI")

    st.write(
        "Ask about forex, indicators, risk management "
        "or market analysis."
    )

    if "messages" not in st.session_state:

        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! Welcome to LOPEZ FX AI. "
                    "Ask me about the markets."
                )
            }
        ]

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input(
        "Ask LOPEZ FX AI anything..."
    )

    if question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        answer = (
            "I can help explain forex concepts, "
            "indicators and risk management. "
            "Use the Trading Terminal to scan markets."
        )

        if "risk" in question.lower():

            answer = (
                "Always protect your capital. Use a stop loss "
                "and test strategies on a demo account "
                "before risking real money."
            )

        elif "rsi" in question.lower():

            answer = (
                "RSI above 70 is often called overbought. "
                "RSI below 30 is often called oversold. "
                "RSI should not be used alone."
            )

        elif "ema" in question.lower():

            answer = (
                "EMA20 and EMA50 help study market direction. "
                "EMA20 above EMA50 can indicate bullish momentum."
            )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        st.rerun()


# -----------------------------
# TRADING TERMINAL
# -----------------------------

with tab2:

    st.subheader("Market Scanner")

    selected = st.selectbox(
        "Choose a market",
        list(MARKETS.keys())
    )

    if st.button(
        "🔍 ANALYZE MARKET",
        use_container_width=True
    ):

        with st.spinner("Analyzing market data..."):

            result = analyze(MARKETS[selected])

        if result is None:

            st.error(
                "Market data unavailable. Try again later."
            )

        else:

            st.session_state["last_result"] = result
            st.session_state["last_market"] = selected

    if "last_result" in st.session_state:

        result = st.session_state["last_result"]
        market = st.session_state["last_market"]

        st.subheader(market)

        st.metric("SIGNAL", result["signal"])

        st.metric(
            "LATEST PRICE",
            f'{result["price"]:.5f}'
        )

        st.metric(
            "RSI",
            f'{result["rsi"]:.2f}'
        )

        st.write("### Market direction")
        st.write(result["trend"])

        st.write("### RSI interpretation")
        st.write(result["rsi_status"])

        st.write("### Signal strength")
        st.write(result["strength"])

        st.write("### Support and resistance")

        st.write(
            f'Support: {result["support"]:.5f}'
        )

        st.write(
            f'Resistance: {result["resistance"]:.5f}'
        )

        st.write("### Why this signal?")

        st.info(result["explanation"])

        for reason in result["reasons"]:
            st.write("• " + reason)

        if result["status"] == "FRESH":

            st.success("Data status: FRESH")

        elif result["status"] == "OLD DATA":

            st.error(
                f'Data status: OLD DATA '
                f'({result["age"]:.1f} hours old)'
            )

        else:

            st.error(
                "Data status: INVALID FUTURE TIMESTAMP"
            )

        if result["signal"] != "WAIT":

            st.write(
                f'**Entry:** {result["entry"]:.5f}'
            )

            st.write(
                f'**Stop Loss:** {result["stop_loss"]:.5f}'
            )

            st.write(
                f'**Take Profit 1:** {result["tp1"]:.5f}'
            )

            st.write(
                f'**Take Profit 2:** {result["tp2"]:.5f}'
            )

        else:

            st.info(
                "No clear entry. Waiting is safer "
                "than forcing a trade."
            )

        # Display only price and EMA lines.
        chart_data = result["chart"][
            ["Close", "EMA20", "EMA50"]
        ].copy()

        st.line_chart(chart_data)

    st.divider()

    st.subheader("Scan all 14 markets")

    if st.button(
        "🔎 SCAN ALL MARKETS",
        use_container_width=True
    ):

        rows = []

        progress = st.progress(0)

        market_items = list(MARKETS.items())

        for i, (name, symbol) in enumerate(market_items):

            try:

                result = analyze(symbol)

                if result:

                    rows.append({
                        "Market": name,
                        "Signal": result["signal"],
                        "Trend": result["trend"],
                        "Price": result["price"],
                        "RSI": round(result["rsi"], 2),
                        "RSI Status": result["rsi_status"],
                        "Strength": result["strength"],
                        "Support": result["support"],
                        "Resistance": result["resistance"],
                        "Data": result["status"]
                    })

            except Exception:
                pass

            progress.progress(
                (i + 1) / len(market_items)
            )

        if rows:

            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True
            )

        else:

            st.error(
                "No market data was returned."
            )


# -----------------------------
# LIVE NEWS CENTRE
# -----------------------------

with tab3:

    st.subheader("📰 Live Forex News Centre")

    st.caption(
        "Forex headlines supplied through the Myfxbook RSS feed."
    )

    if st.button(
        "🔄 REFRESH NEWS",
        use_container_width=True
    ):

        get_forex_news.clear()

    with st.spinner("Loading latest Forex news..."):

        articles = get_forex_news()

    if articles:

        st.success(
            f"{len(articles)} news articles available"
        )

        for article in articles:

            st.markdown(
                "### " + article["title"]
            )

            if article["published"]:

                st.caption(
                    article["published"]
                )

            if article["summary"]:

                st.write(
                    article["summary"],
                    unsafe_allow_html=False
                )

            if article["link"]:

                st.markdown(
                    f'[Read full article]({article["link"]})'
                )

            st.divider()

    else:

        st.warning(
            "The news feed is temporarily unavailable. "
            "Check your internet connection or try refreshing later."
        )


# -----------------------------
# FOOTER
# -----------------------------

st.divider()

st.caption(
    "LOPEZ FX AI | Educational analysis only. "
    "Signals are not guarantees. Verify prices "
    "and use a demo account."
)
