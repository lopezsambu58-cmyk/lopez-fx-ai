
import numpy as np
import pandas as pd


def prepare_data(df):
    """Calculate technical indicators from OHLCV candles."""
    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [str(c).strip().lower() for c in df.columns]
    required = ["open", "high", "low", "close"]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing candle columns: {missing}")

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required).sort_index()
    df = df[~df.index.duplicated(keep="last")]

    if "volume" not in df.columns:
        df["volume"] = 0

    # Moving averages
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    # RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14,
                        adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14,
                        adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df.loc[(avg_loss == 0) & (avg_gain > 0), "rsi"] = 100
    df.loc[(avg_gain == 0) & (avg_loss > 0), "rsi"] = 0

    # MACD
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Average True Range
    previous_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    df["atr"] = true_range.ewm(
        alpha=1 / 14, min_periods=14, adjust=False
    ).mean()

    # Confirmed swing points: a two-candle confirmation on either side.
    df["swing_high"] = (
        (df["high"] > df["high"].shift(1))
        & (df["high"] > df["high"].shift(2))
        & (df["high"] > df["high"].shift(-1))
        & (df["high"] > df["high"].shift(-2))
    )

    df["swing_low"] = (
        (df["low"] < df["low"].shift(1))
        & (df["low"] < df["low"].shift(2))
        & (df["low"] < df["low"].shift(-1))
        & (df["low"] < df["low"].shift(-2))
    )

    # BOS and CHoCH from confirmed swing levels.
    df["structure_event"] = ""
    last_high = None
    last_low = None
    structure_trend = 0

    for i in range(len(df)):
        row = df.iloc[i]

        # Swing confirmation becomes available two candles later.
        confirmed_high_idx = i - 2
        confirmed_low_idx = i - 2

        if confirmed_high_idx >= 0 and bool(
            df["swing_high"].iloc[confirmed_high_idx]
        ):
            last_high = float(df["high"].iloc[confirmed_high_idx])

        if confirmed_low_idx >= 0 and bool(
            df["swing_low"].iloc[confirmed_low_idx]
        ):
            last_low = float(df["low"].iloc[confirmed_low_idx])

        close = float(row["close"])
        event = ""

        if last_high is not None and close > last_high:
            event = "BOS Bullish" if structure_trend >= 0 else "CHoCH Bullish"
            structure_trend = 1
            last_high = None

        elif last_low is not None and close < last_low:
            event = "BOS Bearish" if structure_trend <= 0 else "CHoCH Bearish"
            structure_trend = -1
            last_low = None

        df.iloc[i, df.columns.get_loc("structure_event")] = event

    return df


def find_fvgs(df):
    """Find three-candle fair value gap candidates."""
    gaps = []

    for i in range(2, len(df)):
        first = df.iloc[i - 2]
        current = df.iloc[i]

        if current["low"] > first["high"]:
            gaps.append({
                "type": "Bullish FVG",
                "lower": float(first["high"]),
                "upper": float(current["low"]),
                "index": df.index[i],
            })

        elif current["high"] < first["low"]:
            gaps.append({
                "type": "Bearish FVG",
                "lower": float(current["high"]),
                "upper": float(first["low"]),
                "index": df.index[i],
            })

    return gaps


def find_order_blocks(df, lookback=5):
    """Identify simple candle-based order-block candidates."""
    blocks = []

    for i in range(1, len(df)):
        previous = df.iloc[i - 1]
        current = df.iloc[i]

        if current["close"] > previous["high"] and previous["close"] < previous["open"]:
            blocks.append({
                "type": "Bullish OB candidate",
                "lower": float(previous["low"]),
                "upper": float(previous["high"]),
                "index": df.index[i - 1],
            })

        elif current["close"] < previous["low"] and previous["close"] > previous["open"]:
            blocks.append({
                "type": "Bearish OB candidate",
                "lower": float(previous["low"]),
                "upper": float(previous["high"]),
                "index": df.index[i - 1],
            })

    return blocks[-lookback:]


def find_liquidity(df, window=20, tolerance=0.001):
    """Estimate equal highs/lows and recent liquidity sweeps."""
    recent = df.tail(window)
    if len(recent) < 5:
        return {"levels": [], "sweeps": []}

    scale = float(recent["close"].iloc[-1])
    tolerance_value = max(abs(scale) * tolerance, 1e-8)

    highs = recent["high"].to_numpy(dtype=float)
    lows = recent["low"].to_numpy(dtype=float)

    levels = []

    for i in range(len(recent)):
        if np.sum(np.abs(highs - highs[i]) <= tolerance_value) >= 2:
            level = float(highs[i])
            if not any(
                item["type"] == "Equal highs"
                and abs(item["price"] - level) <= tolerance_value
                for item in levels
            ):
                levels.append({"type": "Equal highs", "price": level})

        if np.sum(np.abs(lows - lows[i]) <= tolerance_value) >= 2:
            level = float(lows[i])
            if not any(
                item["type"] == "Equal lows"
                and abs(item["price"] - level) <= tolerance_value
                for item in levels
            ):
                levels.append({"type": "Equal lows", "price": level})

    last = recent.iloc[-1]
    previous = recent.iloc[:-1]

    sweeps = []
    if len(previous):
        prior_high = float(previous["high"].max())
        prior_low = float(previous["low"].min())

        if last["high"] > prior_high and last["close"] < prior_high:
            sweeps.append({
                "type": "Possible buy-side liquidity sweep",
                "level": prior_high,
            })

        if last["low"] < prior_low and last["close"] > prior_low:
            sweeps.append({
                "type": "Possible sell-side liquidity sweep",
                "level": prior_low,
            })

    return {"levels": levels, "sweeps": sweeps}


def get_support_resistance(df, window=50):
    recent = df.tail(window)
    return {
        "support": float(recent["low"].min()),
        "resistance": float(recent["high"].max()),
    }


def analyze_market(df):
    """Return descriptive, rule-based market observations."""
    if df is None or len(df) < 30:
        raise ValueError("At least 30 candles are needed for analysis.")

    data = prepare_data(df)
    last = data.iloc[-1]

    if last[["ema20", "ema50", "rsi", "atr"]].isna().any():
        raise ValueError("Not enough clean data to calculate indicators.")

    price = float(last["close"])
    trend_score = 0
    observations = []

    if last["ema20"] > last["ema50"]:
        trend_score += 1
        observations.append("EMA20 is above EMA50.")
    elif last["ema20"] < last["ema50"]:
        trend_score -= 1
        observations.append("EMA20 is below EMA50.")

    if price > last["ema50"]:
        trend_score += 1
        observations.append("Price is above EMA50.")
    elif price < last["ema50"]:
        trend_score -= 1
        observations.append("Price is below EMA50.")

    if last["macd"] > last["macd_signal"]:
        trend_score += 1
        observations.append("MACD is above its signal line.")
    elif last["macd"] < last["macd_signal"]:
        trend_score -= 1
        observations.append("MACD is below its signal line.")

    if trend_score >= 2:
        bias = "Bullish conditions"
    elif trend_score <= -2:
        bias = "Bearish conditions"
    else:
        bias = "Mixed or ranging conditions"

    rsi = float(last["rsi"])
    if rsi >= 70:
        rsi_state = "Upper momentum zone; watch for weakening momentum."
    elif rsi <= 30:
        rsi_state = "Lower momentum zone; watch for momentum changes."
    else:
        rsi_state = "RSI is between 30 and 70."

    support_resistance = get_support_resistance(data)
    liquidity = find_liquidity(data)
    fvgs = find_fvgs(data)
    order_blocks = find_order_blocks(data)

    recent_events = data.loc[
        data["structure_event"] != "", ["close", "structure_event"]
    ].tail(10)

    # A descriptive score, not a probability of success.
    confluence_score = round(abs(trend_score) / 3 * 100)

    return {
        "data": data,
        "price": price,
        "bias": bias,
        "trend_score": trend_score,
        "confluence_score": confluence_score,
        "rsi": rsi,
        "rsi_state": rsi_state,
        "macd": float(last["macd"]),
        "macd_signal": float(last["macd_signal"]),
        "atr": float(last["atr"]),
        "observations": observations,
        "support": support_resistance["support"],
        "resistance": support_resistance["resistance"],
        "liquidity": liquidity,
        "fvgs": fvgs[-10:],
        "order_blocks": order_blocks,
        "structure_events": recent_events,
    }
