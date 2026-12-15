
import streamlit as st
import yfinance as yf
import pandas as pd
import feedparser
import re
import numpy as np

from datetime import datetime, timezone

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

NEWS_URL = "https://www.myfxbook.com/rss/latest-forex-news"
CALENDAR_URL = "https://www.myfxbook.com/rss/forex-economic-calendar-events"

STRATEGIES = [
    "EMA Pullback Trend Following",
    "Asian Session Breakout and Retest",
    "SMC Liquidity Sweep + MSS + FVG",
    "Bollinger Band + RSI Mean Reversion",
    "Horizontal Support/Resistance Range Trading",
    "PDH/PDL Engulfing Price Action",
    "5M 9/21/200 EMA Cross Scalping",
    "Daily Fibonacci Structure Swing Trading",
    "High-Impact News Straddle Breakout",
    "Moving Average Golden/Death Cross",
    "MACD Divergence Reversal",
    "Ichimoku Cloud Breakout",
    "Pivot Point Bounce/Breakout",
    "Opening Range Breakout (ORB)"
]

st.title("📈 LOPEZ FX AI")
st.caption("Multi-strategy market analysis and risk management")

st.warning(
    "Educational analysis only. Market data may be delayed. "
    "XAUUSD uses gold futures (GC=F) as a proxy, not spot gold. "
    "Signals are not guaranteed predictions."
)

# =====================================
# MARKET DATA
# =====================================

@st.cache_data(ttl=300)
def get_data(symbol, interval="15m", period="5d"):

    try:
        data = yf.download(
            symbol,
            period=period,
            interval=interval,
            progress=False,
            auto_adjust=True
        )

        if data.empty:
            return pd.DataFrame()

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        required = ["Open", "High", "Low", "Close"]

        if not all(col in data.columns for col in required):
            return pd.DataFrame()

        data = data[required].copy()

        for col in required:
            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

        return data.dropna()

    except Exception:
        return pd.DataFrame()


def add_indicators(data):

    if data.empty:
        return data

    data = data.copy()

    data["EMA9"] = data["Close"].ewm(
        span=9, adjust=False
    ).mean()

    data["EMA20"] = data["Close"].ewm(
        span=20, adjust=False
    ).mean()

    data["EMA21"] = data["Close"].ewm(
        span=21, adjust=False
    ).mean()

    data["EMA50"] = data["Close"].ewm(
        span=50, adjust=False
    ).mean()

    data["EMA200"] = data["Close"].ewm(
        span=200, adjust=False
    ).mean()

    change = data["Close"].diff()

    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["RSI"] = 100 - (100 / (1 + rs))
    data["RSI"] = data["RSI"].fillna(50)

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

    middle = data["Close"].rolling(20).mean()
    deviation = data["Close"].rolling(20).std()

    data["BB_MID"] = middle
    data["BB_UPPER"] = middle + 2 * deviation
    data["BB_LOWER"] = middle - 2 * deviation

    fast = data["Close"].ewm(
        span=12, adjust=False
    ).mean()

    slow = data["Close"].ewm(
        span=26, adjust=False
    ).mean()

    data["MACD"] = fast - slow
    data["MACD_SIGNAL"] = data["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    data["MACD_HIST"] = (
        data["MACD"] - data["MACD_SIGNAL"]
    )

    return data


# =====================================
# SIGNAL HELPER
# =====================================

def make_signal(data, direction, reason, multiplier=1.5):

    if data.empty or len(data) < 3:
        return {
            "signal": "WAIT",
            "reason": "Insufficient data",
            "entry": None,
            "sl": None,
            "tp1": None,
            "tp2": None
        }

    last = data.iloc[-1]

    price = float(last["Close"])
    atr = float(last["ATR"])

    if not np.isfinite(atr) or atr <= 0:
        return {
            "signal": "WAIT",
            "reason": "ATR unavailable",
            "entry": None,
            "sl": None,
            "tp1": None,
            "tp2": None
        }

    if direction not in ["BUY", "SELL"]:
        return {
            "signal": "WAIT",
            "reason": reason,
            "entry": None,
            "sl": None,
            "tp1": None,
            "tp2": None
        }

    risk_distance = atr * multiplier

    if direction == "BUY":
        sl = price - risk_distance
        tp1 = price + risk_distance * 2
        tp2 = price + risk_distance * 3
    else:
        sl = price + risk_distance
        tp1 = price - risk_distance * 2
        tp2 = price - risk_distance * 3

    return {
        "signal": direction,
        "reason": reason,
        "entry": price,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2
    }


def wait_signal(reason):
    return make_signal(
        pd.DataFrame(),
        "WAIT",
        reason
    )


# =====================================
# STRATEGY ENGINE
# =====================================

def strategy_analysis(name, data15, data5, data1h, data1d):

    d15 = add_indicators(data15)
    d5 = add_indicators(data5)
    d1h = add_indicators(data1h)
    d1d = add_indicators(data1d)

    if name == STRATEGIES[0]:

        if len(d15) < 55:
            return wait_signal("Not enough 15-minute data")

        last = d15.iloc[-1]

        if (
            last["EMA20"] > last["EMA50"]
            and last["Low"] <= last["EMA20"]
            and last["Close"] > last["EMA20"]
            and 45 < last["RSI"] < 68
        ):
            return make_signal(
                d15, "BUY",
                "Bullish trend with a pullback to EMA20."
            )

        if (
            last["EMA20"] < last["EMA50"]
            and last["High"] >= last["EMA20"]
            and last["Close"] < last["EMA20"]
            and 32 < last["RSI"] < 55
        ):
            return make_signal(
                d15, "SELL",
                "Bearish trend with a pullback to EMA20."
            )

        return wait_signal("No confirmed EMA pullback")

    # 2. ASIAN SESSION BREAKOUT AND RETEST

    elif name == STRATEGIES[1]:

        if len(d15) < 30:
            return wait_signal("Not enough session data")

        x = d15.copy()

        if x.index.tz is None:
            x.index = x.index.tz_localize("UTC")
        else:
            x.index = x.index.tz_convert("UTC")

        today = x.index[-1].date()

        today_data = x[
            x.index.date == today
        ]

        asian = today_data[
            (today_data.index.hour >= 0)
            & (today_data.index.hour < 6)
        ]

        later = today_data[
            today_data.index.hour >= 6
        ]

        if len(asian) < 4 or len(later) < 2:
            return wait_signal(
                "Asian session range not available yet"
            )

        high = asian["High"].max()
        low = asian["Low"].min()

        last = later.iloc[-1]
        previous = later.iloc[-2]

        atr = float(last["ATR"])

        if not np.isfinite(atr) or atr <= 0:
            return wait_signal("ATR unavailable")

        tolerance = atr * 0.20

        if (
            previous["Close"] > high
            and abs(last["Low"] - high) <= tolerance
            and last["Close"] > high
        ):
            return make_signal(
                d15, "BUY",
                "Price broke above Asian range and retested its high."
            )

        if (
            previous["Close"] < low
            and abs(last["High"] - low) <= tolerance
            and last["Close"] < low
        ):
            return make_signal(
                d15, "SELL",
                "Price broke below Asian range and retested its low."
            )

        return wait_signal(
            "No confirmed Asian range breakout and retest"
        )

    # 3. SMC LIQUIDITY SWEEP + MSS + FVG

    elif name == STRATEGIES[2]:

        if len(d15) < 30:
            return wait_signal("Not enough structure data")

        last = d15.iloc[-1]
        previous = d15.iloc[-2]

        prior = d15.iloc[-22:-2]

        if len(prior) < 15:
            return wait_signal("Insufficient swing structure")

        old_high = prior["High"].max()
        old_low = prior["Low"].min()

        bullish_sweep = (
            last["Low"] < old_low
            and last["Close"] > old_low
        )

        bearish_sweep = (
            last["High"] > old_high
            and last["Close"] < old_high
        )

        bullish_mss = (
            last["Close"] >
            d15["High"].iloc[-7:-2].max()
        )

        bearish_mss = (
            last["Close"] <
            d15["Low"].iloc[-7:-2].min()
        )

        bullish_fvg = (
            last["Low"] > d15["High"].iloc[-3]
        )

        bearish_fvg = (
            last["High"] < d15["Low"].iloc[-3]
        )

        if bullish_sweep and bullish_mss and bullish_fvg:
            return make_signal(
                d15, "BUY",
                "Possible sell-side sweep, bullish structure shift and bullish gap."
            )

        if bearish_sweep and bearish_mss and bearish_fvg:
            return make_signal(
                d15, "SELL",
                "Possible buy-side sweep, bearish structure shift and bearish gap."
            )

        return wait_signal(
            "Sweep, structure shift and FVG conditions did not all agree"
        )

    # 4. BOLLINGER BAND + RSI

    elif name == STRATEGIES[3]:

        last = d15.iloc[-1]

        if (
            last["Close"] < last["BB_LOWER"]
            and last["RSI"] < 30
        ):
            return make_signal(
                d15, "BUY",
                "Price below lower Bollinger Band with oversold RSI."
            )

        if (
            last["Close"] > last["BB_UPPER"]
            and last["RSI"] > 70
        ):
            return make_signal(
                d15, "SELL",
                "Price above upper Bollinger Band with overbought RSI."
            )

        return wait_signal(
            "No Bollinger and RSI extreme combination"
        )

    # 5. HORIZONTAL SUPPORT AND RESISTANCE

    elif name == STRATEGIES[4]:

        if len(d15) < 45:
            return wait_signal("Not enough range data")

        last = d15.iloc[-1]

        recent = d15.iloc[-41:-1]

        support = recent["Low"].min()
        resistance = recent["High"].max()

        atr = float(last["ATR"])

        if not np.isfinite(atr) or atr <= 0:
            return wait_signal("ATR unavailable")

        range_width = resistance - support

        if range_width > atr * 8:
            return wait_signal("Market does not appear range-bound")

        bullish_candle = last["Close"] > last["Open"]
        bearish_candle = last["Close"] < last["Open"]

        if (
            abs(last["Low"] - support) <= atr * 0.25
            and bullish_candle
            and last["RSI"] < 60
        ):
            return make_signal(
                d15, "BUY",
                "Price is reacting bullishly near horizontal support."
            )

        if (
            abs(last["High"] - resistance) <= atr * 0.25
            and bearish_candle
            and last["RSI"] > 40
        ):
            return make_signal(
                d15, "SELL",
                "Price is reacting bearishly near horizontal resistance."
            )

        return wait_signal("No clear range boundary reaction")

    # 6. PDH/PDL ENGULFING PRICE ACTION

    elif name == STRATEGIES[5]:

        if len(d1d) < 3 or len(d15) < 3:
            return wait_signal("Daily or 15-minute data unavailable")

        previous_day = d1d.iloc[-2]

        pdh = previous_day["High"]
        pdl = previous_day["Low"]

        last = d15.iloc[-1]
        previous = d15.iloc[-2]

        bullish_engulfing = (
            last["Close"] > last["Open"]
            and previous["Close"] < previous["Open"]
            and last["Close"] > previous["Open"]
            and last["Open"] < previous["Close"]
        )

        bearish_engulfing = (
            last["Close"] < last["Open"]
            and previous["Close"] > previous["Open"]
            and last["Close"] < previous["Open"]
            and last["Open"] > previous["Close"]
        )

        atr = float(last["ATR"])

        if not np.isfinite(atr) or atr <= 0:
            return wait_signal("ATR unavailable")

        if (
            abs(last["Low"] - pdl) <= atr * 0.35
            and bullish_engulfing
        ):
            return make_signal(
                d15, "BUY",
                "Bullish engulfing near previous-day low."
            )

        if (
            abs(last["High"] - pdh) <= atr * 0.35
            and bearish_engulfing
        ):
            return make_signal(
                d15, "SELL",
                "Bearish engulfing near previous-day high."
            )

        return wait_signal(
            "No qualifying PDH/PDL engulfing pattern"
        )

    # 7. 5M 9/21/200 EMA CROSS

    elif name == STRATEGIES[6]:

        if len(d5) < 205:
            return wait_signal(
                "5-minute 200 EMA needs more data"
            )

        last = d5.iloc[-1]
        previous = d5.iloc[-2]

        if (
            last["EMA9"] > last["EMA21"]
            and previous["EMA9"] <= previous["EMA21"]
            and last["Close"] > last["EMA200"]
        ):
            return make_signal(
                d5, "BUY",
                "5-minute bullish 9/21 EMA cross above EMA200."
            )

        if (
            last["EMA9"] < last["EMA21"]
            and previous["EMA9"] >= previous["EMA21"]
            and last["Close"] < last["EMA200"]
        ):
            return make_signal(
                d5, "SELL",
                "5-minute bearish 9/21 EMA cross below EMA200."
            )

        return wait_signal("No qualifying 5-minute EMA cross")

    # 8. DAILY FIBONACCI STRUCTURE

    elif name == STRATEGIES[7]:

        if len(d1d) < 60:
            return wait_signal("Not enough daily history")

        last = d1d.iloc[-1]

        swing = d1d.iloc[-31:-1]

        high = swing["High"].max()
        low = swing["Low"].min()

        distance = high - low

        if distance <= 0:
            return wait_signal("Invalid Fibonacci range")

        fib_382 = high - distance * 0.382
        fib_618 = high - distance * 0.618

        price = last["Close"]

        if (
            last["EMA50"] > last["EMA200"]
            and fib_618 <= price <= fib_382
            and last["RSI"] > 45
        ):
            return make_signal(
                d1d, "BUY",
                "Bullish daily structure with price in the 38.2%-61.8% retracement zone.",
                2
            )

        if (
            last["EMA50"] < last["EMA200"]
            and high - distance * 0.382 <= price <= high - distance * 0.618
            and last["RSI"] < 55
        ):
            return make_signal(
                d1d, "SELL",
                "Bearish daily structure near a Fibonacci retracement zone.",
                2
            )

        return wait_signal("No qualifying daily Fibonacci setup")

    # 9. HIGH IMPACT NEWS STRADDLE

    elif name == STRATEGIES[8]:

        return wait_signal(
            "Not automated: RSS headlines do not provide a verified "
            "scheduled event time, spread or broker execution data. "
            "Do not place automatic straddle orders."
        )

    # 10. GOLDEN / DEATH CROSS

    elif name == STRATEGIES[9]:

        if len(d1d) < 205:
            return wait_signal("Daily 200 EMA needs more history")

        last = d1d.iloc[-1]
        previous = d1d.iloc[-2]

        if (
            last["EMA50"] > last["EMA200"]
            and previous["EMA50"] <= previous["EMA200"]
        ):
            return make_signal(
                d1d, "BUY",
                "Daily golden cross: EMA50 crossed above EMA200.",
                2
            )

        if (
            last["EMA50"] < last["EMA200"]
            and previous["EMA50"] >= previous["EMA200"]
        ):
            return make_signal(
                d1d, "SELL",
                "Daily death cross: EMA50 crossed below EMA200.",
                2
            )

        return wait_signal("No new daily golden/death cross")

    # 11. MACD DIVERGENCE

    elif name == STRATEGIES[10]:

        if len(d15) < 40:
            return wait_signal("Not enough MACD history")

        recent = d15.iloc[-20:]
        earlier = d15.iloc[-40:-20]

        price_recent = recent["Close"].min()
        price_earlier = earlier["Close"].min()

        macd_recent = recent["MACD_HIST"].min()
        macd_earlier = earlier["MACD_HIST"].min()

        high_recent = recent["Close"].max()
        high_earlier = earlier["Close"].max()

        macd_high_recent = recent["MACD_HIST"].max()
        macd_high_earlier = earlier["MACD_HIST"].max()

        if (
            price_recent < price_earlier
            and macd_recent > macd_earlier
            and d15.iloc[-1]["MACD_HIST"] > 0
        ):
            return make_signal(
                d15, "BUY",
                "Possible bullish MACD divergence."
            )

        if (
            high_recent > high_earlier
            and macd_high_recent < macd_high_earlier
            and d15.iloc[-1]["MACD_HIST"] < 0
        ):
            return make_signal(
                d15, "SELL",
                "Possible bearish MACD divergence."
            )

        return wait_signal("No qualifying MACD divergence")

    # 12. ICHIMOKU CLOUD BREAKOUT

    elif name == STRATEGIES[11]:

        if len(d15) < 60:
            return wait_signal("Not enough Ichimoku history")

        conversion = (
            d15["High"].rolling(9).max()
            + d15["Low"].rolling(9).min()
        ) / 2

        base = (
            d15["High"].rolling(26).max()
            + d15["Low"].rolling(26).min()
        ) / 2

        span_a = (conversion + base) / 2

        span_b = (
            d15["High"].rolling(52).max()
            + d15["Low"].rolling(52).min()
        ) / 2

        last = d15.iloc[-1]

        cloud_top = max(
            float(span_a.iloc[-1]),
            float(span_b.iloc[-1])
        )

        cloud_bottom = min(
            float(span_a.iloc[-1]),
            float(span_b.iloc[-1])
        )

        if (
            last["Close"] > cloud_top
            and conversion.iloc[-1] > base.iloc[-1]
        ):
            return make_signal(
                d15, "BUY",
                "Price is above the Ichimoku cloud with bullish conversion/base lines."
            )

        if (
            last["Close"] < cloud_bottom
            and conversion.iloc[-1] < base.iloc[-1]
        ):
            return make_signal(
                d15, "SELL",
                "Price is below the Ichimoku cloud with bearish conversion/base lines."
            )

        return wait_signal("No Ichimoku cloud breakout")

    # 13. PIVOT POINT BOUNCE / BREAKOUT

    elif name == STRATEGIES[12]:

        if len(d1d) < 3:
            return wait_signal("Previous daily candle unavailable")

        previous = d1d.iloc[-2]

        pivot = (
            previous["High"]
            + previous["Low"]
            + previous["Close"]
        ) / 3

        r1 = 2 * pivot - previous["Low"]
        s1 = 2 * pivot - previous["High"]

        last = d15.iloc[-1]
        prior = d15.iloc[-2]

        if (
            prior["Close"] <= pivot
            and last["Close"] > pivot
            and last["Close"] > last["Open"]
        ):
            return make_signal(
                d15, "BUY",
                "Bullish pivot point breakout."
            )

        if (
            prior["Close"] >= pivot
            and last["Close"] < pivot
            and last["Close"] < last["Open"]
        ):
            return make_signal(
                d15, "SELL",
                "Bearish pivot point breakout."
            )

        if (
            abs(last["Low"] - s1) < last["ATR"] * 0.2
            and last["Close"] > last["Open"]
        ):
            return make_signal(
                d15, "BUY",
                "Bullish reaction near daily S1."
            )

        if (
            abs(last["High"] - r1) < last["ATR"] * 0.2
            and last["Close"] < last["Open"]
        ):
            return make_signal(
                d15, "SELL",
                "Bearish reaction near daily R1."
            )

        return wait_signal("No pivot point setup")

    # 14. OPENING RANGE BREAKOUT

    elif name == STRATEGIES[13]:

        if len(d15) < 20:
            return wait_signal("Not enough opening range data")

        opening_hour = st.session_state.get(
            "orb_hour", 7
        )

        x = d15.copy()

        if x.index.tz is None:
            x.index = x.index.tz_localize("UTC")
        else:
            x.index = x.index.tz_convert("UTC")

        today = x.index[-1].date()

        today_data = x[
            x.index.date == today
        ]

        opening = today_data[
            today_data.index.hour == opening_hour
        ]

        later = today_data[
            today_data.index.hour > opening_hour
        ]

        if len(opening) < 1 or len(later) < 2:
            return wait_signal(
                "Opening range or later candles unavailable"
            )

        range_high = opening["High"].max()
        range_low = opening["Low"].min()

        last = later.iloc[-1]
        previous = later.iloc[-2]

        atr = float(last["ATR"])

        if not np.isfinite(atr) or atr <= 0:
            return wait_signal("ATR unavailable")

        tolerance = atr * 0.2

        if (
            previous["Close"] > range_high
            and abs(last["Low"] - range_high) <= tolerance
            and last["Close"] > range_high
        ):
            return make_signal(
                d15, "BUY",
                "Opening range breakout with bullish retest."
            )

        if (
            previous["Close"] < range_low
            and abs(last["High"] - range_low) <= tolerance
            and last["Close"] < range_low
        ):
            return make_signal(
                d15, "SELL",
                "Opening range breakdown with bearish retest."
            )

        return wait_signal("No confirmed opening range retest")

    return wait_signal("Strategy not recognised")


# =====================================
# NEWS FUNCTIONS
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
        "interest rate", "rate decision",
        "central bank", "nonfarm payroll",
        "non-farm payroll", "nfp", "cpi",
        "core inflation", "inflation rate",
        "fomc", "federal reserve", "ecb",
        "boe", "boj", "rba", "gdp",
        "unemployment rate"
    ]

    medium_words = [
        "retail sales", "manufacturing",
        "pmi", "trade balance",
        "employment change", "wages",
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
        if re.search(r"\b" + currency + r"\b", text):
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
            "No major currency identified. "
            "Read the full article."
        )

    return (
        "Potentially relevant currencies: "
        + ", ".join(matches)
        + ". This is a keyword match, not a market prediction."
    )


# =====================================
# TABS
# =====================================

tab1, tab2, tab3 = st.tabs([
    "💬 AI CHAT",
    "📊 TRADING TERMINAL",
    "📰 NEWS CENTRE"
])


# =====================================
# AI CHAT
# =====================================

with tab1:

    st.subheader("Chat with LOPEZ FX AI")

    st.write(
        "Ask about forex, strategies, indicators "
        "or risk management."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = [{
            "role": "assistant",
            "content": (
                "Hello! Welcome to LOPEZ FX AI. "
                "Ask me about trading strategies or risk management."
            )
        }]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input(
        "Ask LOPEZ FX AI anything..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        q = question.lower()

        if "risk" in q:
            answer = (
                "Risk management protects your account. "
                "Set a stop loss, calculate position size, "
                "and test strategies on a demo account."
            )

        elif "strategy" in q:
            answer = (
                "LOPEZ FX AI includes 14 strategy screens. "
                "Each strategy can return BUY, SELL or WAIT. "
                "These are rule-based tests, not guaranteed predictions."
            )

        elif "rsi" in q:
            answer = (
                "RSI above 70 is often called overbought. "
                "RSI below 30 is often called oversold. "
                "RSI should not be used alone."
            )

        elif "ema" in q:
            answer = (
                "Moving averages help identify trend direction. "
                "A moving average cross can lag behind price."
            )

        else:
            answer = (
                "I can explain forex strategies, indicators "
                "and risk management. Use the Trading Terminal "
                "to run the strategy scanner."
            )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        st.rerun()


# =====================================
# TRADING TERMINAL
# =====================================

with tab2:

    st.subheader("14-Strategy Trading Terminal")

    selected = st.selectbox(
        "Choose a market",
        list(MARKETS.keys())
    )

    st.caption(
        "Strategy timeframes vary. The scanner retrieves "
        "5-minute, 15-minute, 1-hour and daily data."
    )

    st.session_state["orb_hour"] = st.selectbox(
        "ORB opening hour (UTC)",
        list(range(24)),
        index=7,
        help="Choose the UTC hour used to define the opening range."
    )

    if st.button(
        "🚀 RUN 14 STRATEGIES",
        use_container_width=True
    ):

        symbol = MARKETS[selected]

        with st.spinner(
            "Loading market data and testing strategies..."
        ):

            d15 = get_data(symbol, "15m", "5d")
            d5 = get_data(symbol, "5m", "5d")
            d1h = get_data(symbol, "1h", "30d")
            d1d = get_data(symbol, "1d", "2y")

            results = []

            if not d15.empty:

                for strategy in STRATEGIES:

                    try:
                        result = strategy_analysis(
                            strategy,
                            d15,
                            d5,
                            d1h,
                            d1d
                        )

                    except Exception as error:
                        result = wait_signal(
                            "Could not calculate: " + str(error)
                        )

                    results.append({
                        "Strategy": strategy,
                        **result
                    })

            st.session_state["strategy_results"] = results
            st.session_state["strategy_market"] = selected

            st.session_state["market_data"] = d15

    if "strategy_results" in st.session_state:

        results = st.session_state["strategy_results"]
        market = st.session_state["strategy_market"]

        st.subheader("Results: " + market)

        if not results:

            st.error("No market data was returned.")

        else:

            result_df = pd.DataFrame(results)

            buy_count = sum(
                1 for r in results
                if r["signal"] == "BUY"
            )

            sell_count = sum(
                1 for r in results
                if r["signal"] == "SELL"
            )

            wait_count = sum(
                1 for r in results
                if r["signal"] == "WAIT"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("BUY", buy_count)
            c2.metric("SELL", sell_count)
            c3.metric("WAIT", wait_count)

            st.dataframe(
                result_df[
                    ["Strategy", "signal", "reason"]
                ].rename(columns={
                    "signal": "Signal",
                    "reason": "Explanation"
                }),
                use_container_width=True,
                hide_index=True
            )

            if buy_count >= 8 and buy_count > sell_count:
                st.success(
                    "BUY agreement: at least 8 strategies show BUY. "
                    "This is not proof of a profitable trade."
                )

            elif sell_count >= 8 and sell_count > buy_count:
                st.error(
                    "SELL agreement: at least 8 strategies show SELL. "
                    "This is not proof of a profitable trade."
                )

            else:
                st.warning(
                    "NO STRONG AGREEMENT — WAIT. "
                    "Strategies do not show sufficient agreement."
                )

            st.divider()

            st.subheader("Strategy detail")

            chosen_strategy = st.selectbox(
                "Choose a strategy to inspect",
                STRATEGIES
            )

            chosen = next(
                r for r in results
                if r["Strategy"] == chosen_strategy
            )

            st.metric(
                "Strategy signal",
                chosen["signal"]
            )

            st.write(chosen["reason"])

            if chosen["signal"] != "WAIT":

                st.write(
                    f'Entry: {chosen["entry"]:.5f}'
                )

                st.write(
                    f'Stop Loss: {chosen["sl"]:.5f}'
                )

                st.write(
                    f'Take Profit 1: {chosen["tp1"]:.5f}'
                )

                st.write(
                    f'Take Profit 2: {chosen["tp2"]:.5f}'
                )

            # =================================
            # RISK MANAGER
            # =================================

            st.divider()
            st.subheader("💰 USD Risk Management Calculator")

            st.caption(
                "This calculator is not connected to your broker. "
                "Enter the account and instrument specifications yourself."
            )

            col1, col2 = st.columns(2)

            with col1:

                balance = st.number_input(
                    "Account balance (USD)",
                    min_value=1.0,
                    value=1000.0,
                    step=50.0
                )

                risk_percent = st.number_input(
                    "Risk per trade (%)",
                    min_value=0.1,
                    max_value=5.0,
                    value=0.5,
                    step=0.1
                )

                daily_loss_percent = st.number_input(
                    "Today's loss so far (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=0.0,
                    step=0.25
                )

            with col2:

                daily_limit = st.number_input(
                    "Daily loss limit (%)",
                    min_value=0.5,
                    max_value=10.0,
                    value=2.0,
                    step=0.5
                )

                pip_size = st.number_input(
                    "Price movement per pip",
                    min_value=0.000001,
                    value=(
                        0.01 if "JPY" in selected
                        else 0.01 if selected == "XAUUSD"
                        else 0.0001
                    ),
                    format="%.6f"
                )

                pip_value = st.number_input(
                    "USD value per pip for 1.00 lot",
                    min_value=0.01,
                    value=10.0,
                    step=0.5,
                    help=(
                        "Enter the value from your broker's contract "
                        "specifications. Do not assume this is correct "
                        "for every instrument."
                    )
                )

            risk_usd = balance * risk_percent / 100
            daily_loss_usd = balance * daily_loss_percent / 100
            daily_limit_usd = balance * daily_limit / 100

            st.write(
                f"Risk amount per trade: **${risk_usd:.2f}**"
            )

            st.write(
                f"Daily loss so far: **${daily_loss_usd:.2f}**"
            )

            st.write(
                f"Daily loss limit: **${daily_limit_usd:.2f}**"
            )

            if daily_loss_percent >= daily_limit:

                st.error(
                    "DAILY LOSS LIMIT REACHED. "
                    "Stop trading for the day."
                )

            elif chosen["signal"] == "WAIT":

                st.info(
                    "No position size calculated because "
                    "this strategy currently says WAIT."
                )

            else:

                entry = chosen["entry"]
                stop = chosen["sl"]

                stop_distance = abs(entry - stop)

                stop_pips = stop_distance / pip_size

                if stop_pips <= 0:

                    st.error("Invalid stop-loss distance.")

                else:

                    position_lots = (
                        risk_usd /
                        (stop_pips * pip_value)
                    )

                    reward_distance = abs(
                        chosen["tp1"] - entry
                    )

                    reward_risk = (
                        reward_distance / stop_distance
                    )

                    st.metric(
                        "Estimated position size",
                        f"{position_lots:.3f} lots"
                    )

                    st.metric(
                        "Stop distance",
                        f"{stop_pips:.1f} pips"
                    )

                    st.metric(
                        "Risk amount",
                        f"${risk_usd:.2f}"
                    )

                    st.metric(
                        "TP1 risk/reward",
                        f"1:{reward_risk:.2f}"
                    )

                    if reward_risk < 2:
                        st.warning(
                            "Risk/reward is below 1:2. "
                            "Consider waiting for a better setup."
                        )

                    st.warning(
                        "Position size is only an estimate. "
                        "Spread, commission, slippage, contract size "
                        "and broker minimum lot rules can change the result."
                    )

            # =================================
            # CHART
            # =================================

            st.divider()
            st.subheader("15-minute market chart")

            chart = add_indicators(
                st.session_state["market_data"]
            )

            if not chart.empty:

                st.line_chart(
                    chart[
                        ["Close", "EMA20", "EMA50"]
                    ]
                )

    st.divider()

    st.subheader("Scan all 14 markets")

    if st.button(
        "🔎 SCAN ALL MARKETS",
        use_container_width=True
    ):

        rows = []
        progress = st.progress(0)

        for i, (name, symbol) in enumerate(
            MARKETS.items()
        ):

            try:

                d15 = get_data(symbol, "15m", "5d")
                d5 = get_data(symbol, "5m", "5d")
                d1h = get_data(symbol, "1h", "30d")
                d1d = get_data(symbol, "1d", "2y")

                if not d15.empty:

                    votes = {
                        "BUY": 0,
                        "SELL": 0,
                        "WAIT": 0
                    }

                    for strategy in STRATEGIES:

                        try:
                            result = strategy_analysis(
                                strategy,
                                d15,
                                d5,
                                d1h,
                                d1d
                            )

                            votes[result["signal"]] += 1

                        except Exception:
                            votes["WAIT"] += 1

                    if (
                        votes["BUY"] >= 8
                        and votes["BUY"] > votes["SELL"]
                    ):
                        combined = "BUY"

                    elif (
                        votes["SELL"] >= 8
                        and votes["SELL"] > votes["BUY"]
                    ):
                        combined = "SELL"

                    else:
                        combined = "WAIT"

                    rows.append({
                        "Market": name,
                        "Combined": combined,
                        "BUY": votes["BUY"],
                        "SELL": votes["SELL"],
                        "WAIT": votes["WAIT"]
                    })

            except Exception:
                pass

            progress.progress(
                (i + 1) / len(MARKETS)
            )

        if rows:

            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True,
                hide_index=True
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

    news_section, calendar_section, analysis_section = st.tabs([
        "📰 Forex Headlines",
        "📅 Economic Calendar",
        "🔎 News Analysis"
    ])

    with news_section:

        st.subheader("Latest Forex Headlines")

        with st.spinner("Loading Forex headlines..."):
            news_articles = get_feed(NEWS_URL)

        filtered_news = []

        for article in news_articles:

            text = (
                article["title"] + " "
                + article["summary"]
            )

            mentioned = find_currencies(text)

            if (
                selected_currencies
                and (
                    not mentioned
                    or any(
                        currency in selected_currencies
                        for currency in mentioned
                    )
                )
            ):
                filtered_news.append(article)

        if filtered_news:

            st.success(
                f"{len(filtered_news)} matching news articles"
            )

            for article in filtered_news:

                text = (
                    article["title"] + " "
                    + article["summary"]
                )

                mentioned = find_currencies(text)

                st.markdown("### " + article["title"])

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

                st.write(analyze_news_text(text))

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

    with calendar_section:

        st.subheader("Economic Calendar Events")

        st.caption(
            "This RSS feed may not contain every event, "
            "event value or verified event time."
        )

        with st.spinner("Loading calendar events..."):
            calendar_events = get_feed(CALENDAR_URL)

        filtered_events = []

        for event in calendar_events:

            text = (
                event["title"] + " "
                + event["summary"]
            )

            mentioned = find_currencies(text)

            if (
                selected_currencies
                and (
                    not mentioned
                    or any(
                        currency in selected_currencies
                        for currency in mentioned
                    )
                )
            ):
                filtered_events.append(event)

        if filtered_events:

            st.success(
                f"{len(filtered_events)} matching calendar events"
            )

            for event in filtered_events:

                text = (
                    event["title"] + " "
                    + event["summary"]
                )

                st.markdown("### " + event["title"])

                if event["published"]:
                    st.caption(event["published"])

                mentioned = find_currencies(text)

                if mentioned:
                    st.write(
                        "Currency: " + ", ".join(mentioned)
                    )

                st.write(
                    "Screening category: "
                    + classify_impact(text)
                )

                if event["summary"]:
                    st.write(event["summary"])

                st.caption(
                    "Actual, forecast and previous values "
                    "are not verified by this display."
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

    with analysis_section:

        st.subheader("News-to-Market Analysis")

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
                        "No major currency code was identified."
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
                    "Keyword screening is not an AI prediction. "
                    "Actual market direction depends on the data, "
                    "expectations and broader market conditions."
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
    "Signals are rule-based strategy tests, not guaranteed predictions. "
    "Verify data independently and use demo testing."
)
