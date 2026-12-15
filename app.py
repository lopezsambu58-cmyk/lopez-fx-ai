
import streamlit as st
import yfinance as yf
import pandas as pd
import feedparser
import re

st.set_page_config(
    page_title="LOPEZ FX AI",
    page_icon="📈",
    layout="wide"
)

# =====================================
# SETTINGS
# =====================================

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

CURRENCIES = [
    "USD", "EUR", "GBP", "JPY",
    "AUD", "NZD", "CAD", "CHF"
]

NEWS_URL = (
    "https://www.myfxbook.com/rss/latest-forex-news"
)

CALENDAR_URL = (
    "https://www.myfxbook.com/rss/forex-economic-calendar-events"
)

st.title("📈 LOPEZ FX AI")
st.caption("Your personal market analysis assistant")

st.warning(
    "Educational analysis only. Market data may be delayed. "
    "XAUUSD uses gold futures (GC=F), not spot gold."
)


# =====================================
# MARKET DATA
# =====================================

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


# =====================================
# MARKET ANALYSIS
# =====================================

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

    if signal == "BUY":
        explanation = (
            "Bullish EMA direction and RSI conditions agree."
        )
    elif signal == "SELL":
        explanation = (
            "Bearish EMA direction and RSI conditions agree."
        )
    else:
        explanation = (
            "The indicators do not show a clear entry."
        )

    last_time = pd.Timestamp(data.index[-1])

    if last_time.tzinfo is None:
        last_time = last_time.tz_localize("UTC")
    else:
        last_time = last_time.tz_convert("UTC")

    now = pd.Timestamp.now(tz="UTC")

    age_hours = (
        now - last_time
    ).total_seconds() / 3600

    if age_hours < 0:
        status = "INVALID FUTURE TIMESTAMP"
        age_hours = abs(age_hours)
    else:
        status = (
            "FRESH" if age_hours <= 2 else "OLD DATA"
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
        "entry": price,
        "stop_loss": sl,
        "tp1": tp1,
        "tp2": tp2,
        "age": age_hours,
        "status": status,
        "chart": data
    }


# =====================================
# NEWS AND ECONOMIC CALENDAR
# =====================================

@st.cache_data(ttl=300)
def get_feed(url):

    try:
        feed = feedparser.parse(url)

        articles = []

        for item in feed.entries[:50]:

            articles.append({
                "title": item.get("title", "Untitled"),
                "summary": item.get("summary", ""),
                "link": item.get("link", ""),
                "published": item.get("published", "")
            })

        return articles

    except Exception:
        return []


def classify_impact(text):

    text = text.lower()

    high_words = [
        "interest rate",
        "rate decision",
        "central bank",
        "nonfarm payroll",
        "non-farm payroll",
        "nfp",
        "cpi",
        "core inflation",
        "inflation rate",
        "fomc",
        "federal reserve",
        "ecb",
        "boe",
        "boj",
        "rba",
        "gdp",
        "unemployment rate"
    ]

    medium_words = [
        "retail sales",
        "manufacturing",
        "pmi",
        "trade balance",
        "employment change",
        "wages",
        "consumer confidence"
    ]

    if any(word in text for word in high_words):
        return "POTENTIALLY HIGH"

    if any(word in text for word in medium_words):
        return "POTENTIALLY MEDIUM"

    return "NOT CLASSIFIED"


def find_currencies(text):

    text = text.upper()

    found = []

    for currency in CURRENCIES:

        if re.search(
            r"\b" + currency + r"\b",
            text
        ):
            found.append(currency)

    return found


def analyze_news_text(text):

    text_lower = text.lower()

    effects = {
        "USD": [
            "federal reserve", "fed", "fomc",
            "us inflation", "us cpi", "nonfarm",
            "non-farm payroll", "us jobs",
            "treasury", "dollar"
        ],
        "EUR": [
            "ecb", "european central bank",
            "eurozone", "euro area", "euro"
        ],
        "GBP": [
            "bank of england", "boe",
            "british pound", "uk inflation",
            "britain", "united kingdom"
        ],
        "JPY": [
            "bank of japan", "boj",
            "japanese yen", "japan"
        ],
        "AUD": [
            "reserve bank of australia", "rba",
            "australian dollar", "australia"
        ],
        "NZD": [
            "reserve bank of new zealand",
            "rbnz", "new zealand dollar"
        ],
        "CAD": [
            "bank of canada", "boc",
            "canadian dollar", "canada"
        ],
        "CHF": [
            "swiss national bank", "snb",
            "swiss franc", "switzerland"
        ]
    }

    matches = []

    for currency, keywords in effects.items():

        if any(word in text_lower for word in keywords):
            matches.append(currency)

    if not matches:
        return (
            "No major currency could be identified "
            "from the headline. Read the full article."
        )

    return (
        "Potentially relevant currencies: "
        + ", ".join(matches)
        + ". This is a keyword match, not a prediction "
        "of whether those currencies will rise or fall."
    )


# =====================================
# TABS
# =====================================

tab1, tab2, tab3 = st.tabs(
    [
        "💬 AI CHAT",
        "📊 TRADING TERMINAL",
        "📰 NEWS CENTRE"
    ]
)


# =====================================
# AI CHAT
# =====================================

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
            "I can explain forex concepts, indicators "
            "and risk management. Use the Trading Terminal "
            "to scan markets."
        )

        if "risk" in question.lower():

            answer = (
                "Always protect your capital. Use a stop loss "
                "and test strategies on a demo account."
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


# =====================================
# TRADING TERMINAL
# =====================================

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

        st.info(result["explanation"])

        if result["status"] == "FRESH":
            st.success("Data status: FRESH")
        elif result["status"] == "OLD DATA":
            st.error(
                f'Data status: OLD DATA '
                f'({result["age"]:.1f} hours old)'
            )
        else:
            st.error("Invalid future timestamp")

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
                        "Strength": result["strength"],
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

            st.error("No market data was returned.")


# =====================================
# NEWS CENTRE
# =====================================

with tab3:

    st.subheader("📰 LOPEZ FX AI NEWS CENTRE")

    st.caption(
        "Forex headlines and economic calendar events."
    )

    if st.button(
        "🔄 REFRESH NEWS AND CALENDAR",
        use_container_width=True
    ):

        get_feed.clear()

    selected_currencies = st.multiselect(
        "Filter by currencies",
        CURRENCIES,
        default=CURRENCIES
    )

    news_section, calendar_section, analysis_section = st.tabs(
        [
            "📰 Forex Headlines",
            "📅 Economic Calendar",
            "🔎 News Analysis"
        ]
    )

    # ---------------------------------
    # FOREX HEADLINES
    # ---------------------------------

    with news_section:

        st.subheader("Latest Forex Headlines")

        with st.spinner("Loading Forex headlines..."):

            news_articles = get_feed(NEWS_URL)

        filtered_news = []

        for article in news_articles:

            text = (
                article["title"] + " " + article["summary"]
            )

            mentioned = find_currencies(text)

            if not selected_currencies:
                continue

            if (
                not mentioned
                or any(
                    currency in selected_currencies
                    for currency in mentioned
                )
            ):
                filtered_news.append(article)

        if filtered_news:

            st.success(
                f"{len(filtered_news)} matching news articles"
            )

            for article in filtered_news:

                text = (
                    article["title"] + " " + article["summary"]
                )

                mentioned = find_currencies(text)

                st.markdown(
                    "### " + article["title"]
                )

                if article["published"]:
                    st.caption(article["published"])

                if mentioned:
                    st.write(
                        "Currencies mentioned: "
                        + ", ".join(mentioned)
                    )

                st.write(
                    "Impact screening: "
                    + classify_impact(text)
                )

                st.write(
                    analyze_news_text(text)
                )

                if article["summary"]:
                    st.write(article["summary"])

                if article["link"]:
                    st.markdown(
                        f'[Read full article]({article["link"]})'
                    )

                st.divider()

        else:

            st.info(
                "No matching headlines found, or the news feed "
                "is temporarily unavailable."
            )

    # ---------------------------------
    # ECONOMIC CALENDAR
    # ---------------------------------

    with calendar_section:

        st.subheader("Economic Calendar Events")

        st.caption(
            "Events come from the Myfxbook calendar RSS feed. "
            "This feed may not contain every event or every data figure."
        )

        with st.spinner("Loading calendar events..."):

            calendar_events = get_feed(CALENDAR_URL)

        filtered_events = []

        for event in calendar_events:

            text = (
                event["title"] + " " + event["summary"]
            )

            mentioned = find_currencies(text)

            if not selected_currencies:
                continue

            if (
                not mentioned
                or any(
                    currency in selected_currencies
                    for currency in mentioned
                )
            ):
                filtered_events.append(event)

        if filtered_events:

            st.success(
                f"{len(filtered_events)} matching calendar events"
            )

            for event in filtered_events:

                text = (
                    event["title"] + " " + event["summary"]
                )

                mentioned = find_currencies(text)
                impact = classify_impact(text)

                st.markdown(
                    "### " + event["title"]
                )

                if event["published"]:
                    st.caption(event["published"])

                if mentioned:
                    st.write(
                        "Currency: " + ", ".join(mentioned)
                    )

                st.write(
                    "Screening category: " + impact
                )

                if event["summary"]:
                    st.write(event["summary"])

                st.caption(
                    "Actual: Not supplied by this feed | "
                    "Forecast: Not supplied by this feed | "
                    "Previous: Not supplied by this feed"
                )

                if event["link"]:
                    st.markdown(
                        f'[Event details]({event["link"]})'
                    )

                st.divider()

        else:

            st.info(
                "No matching events found, or the calendar "
                "feed is temporarily unavailable."
            )

    # ---------------------------------
    # NEWS ANALYSIS
    # ---------------------------------

    with analysis_section:

        st.subheader("News-to-Market Analysis")

        st.write(
            "Paste a news headline or economic announcement "
            "to identify potentially affected currencies."
        )

        user_news = st.text_area(
            "Paste news here",
            placeholder=(
                "Example: US inflation rises more than expected..."
            )
        )

        if st.button("🔎 ANALYZE NEWS"):

            if user_news.strip():

                matches = find_currencies(user_news)

                st.write("### Currency screening")

                if matches:

                    st.write(
                        "Potentially affected currencies: "
                        + ", ".join(matches)
                    )

                else:

                    st.info(
                        "No major currency code was identified. "
                        "Check the headline and its context."
                    )

                st.write("### Impact screening")

                st.write(
                    classify_impact(user_news)
                )

                st.write("### Possible market relevance")

                st.write(
                    analyze_news_text(user_news)
                )

                st.warning(
                    "This is keyword-based screening, not an "
                    "AI prediction. Actual market direction depends "
                    "on the data, expectations, positioning and "
                    "broader market conditions."
                )

            else:

                st.warning(
                    "Please paste a headline or announcement first."
                )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "LOPEZ FX AI | Educational analysis only. "
    "Market signals and news screening are not guarantees. "
    "Verify data independently and test on a demo account."
)
