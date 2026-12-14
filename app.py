import streamlit as st
import yfinance as yf
import pandas as pd
from datetime import datetime, timezone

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

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = {"Close", "High", "Low"}
    if not required.issubset(set(data.columns)):
        return pd.DataFrame()

    return data.dropna(
        subset=["Close", "High", "Low"]
    ).copy()


def analyze(symbol):
    data = get_data(symbol)

    if data.empty or len(data) < 50:
        return None

    data["EMA20"] = data["Close"].ewm(
        span=20, adjust=False
    ).mean()

    data["EMA50"] = data["Close"].ewm(
        span=50, adjust=False
    ).mean()

    change = data["Close"].diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean().replace(
        0, float("nan")
    )

    rs = avg_gain / avg_loss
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
        axis=1,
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
        explanation = (
            "BUY setup: bullish EMA direction "
            "and RSI conditions agree."
        )
    elif signal == "SELL":
        explanation = (
            "SELL setup: bearish EMA direction "
            "and RSI conditions agree."
        )
    else:
        explanation = (
            "WAIT: the indicators do not show "
            "a clear setup."
        )

    last_time = pd.Timestamp(data.index[-1])

    if last_time.tzinfo is None:
        last_time = last_time.tz_localize("UTC")
    else:
        last_time = last_time.tz_convert("UTC")

    now = pd.Timestamp.now(tz="UTC")

    age_hours = max(
        0,
        (now - last_time).total_seconds() / 3600,
    )

    status = (
        "FRESH" if age_hours <= 2 else "OLD DATA"
    )
