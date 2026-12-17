"""
Forex AI Assistant: Streamlit web app.

Needs forex_ai.py in the same folder (it holds the market-data and signal logic).
Keys are read from Streamlit Secrets (see README) or from environment variables.
"""

import json
import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Forex AI Assistant", page_icon="📈", layout="centered")

KEYS = ("ANTHROPIC_API_KEY", "OANDA_API_KEY", "OANDA_ACCOUNT_ID")


def secret(name):
    """Read a value from Streamlit Secrets, falling back to environment variables."""
    value = None
    try:
        if name in st.secrets:
            value = str(st.secrets[name])
    except Exception:
        pass
    if value is None:
        value = os.environ.get(name)
    # Remove stray spaces or quote marks that sneak in when pasting.
    return value.strip().strip('"').strip("'").strip() if value else value


# Make the keys visible to the engine before it is imported.
for _k in KEYS:
    _v = secret(_k)
    if _v:
        os.environ[_k] = _v

import forex_ai as fx  # noqa: E402

# Streamlit keeps imported modules between reruns, so refresh the keys every time.
fx.ANTHROPIC_KEY = os.environ.get("ANTHROPIC_API_KEY")
fx.OANDA_KEY = os.environ.get("OANDA_API_KEY")
fx.OANDA_ACCOUNT = os.environ.get("OANDA_ACCOUNT_ID")

TIMEFRAMES = ["M15", "M30", "H1", "H4", "D"]


def show_ai(text):
    """Show AI text. Dollar signs are escaped so $ amounts are not turned into math."""
    st.markdown(text.replace("$", "\\$"))


# ---------- access control ----------
app_password = secret("APP_PASSWORD")
if app_password and not st.session_state.get("authed"):
    st.title("📈 Forex AI Assistant")
    pw = st.text_input("Password", type="password")
    if pw:
        if pw == app_password:
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("Wrong password.")
    st.stop()

st.title("📈 Forex AI Assistant")

missing = [k for k in KEYS if not os.environ.get(k)]
if missing:
    st.error("Missing keys: " + ", ".join(missing))
    st.markdown(
        "Add them in **Manage app > Settings > Secrets** and paste this, with your own values:\n\n"
        "```toml\n"
        'ANTHROPIC_API_KEY = "sk-ant-..."\n'
        'OANDA_API_KEY = "your-oanda-demo-token"\n'
        'OANDA_ACCOUNT_ID = "101-001-1234567-001"\n'
        'APP_PASSWORD = "choose-a-password"\n'
        "```\n"
        "Save, then reboot the app."
    )
    st.stop()

if not app_password:
    st.warning(
        "No password set: anyone with this link can use the app and spend your API credit. "
        'Add `APP_PASSWORD = "..."` in Secrets to lock it.'
    )


@st.cache_data(ttl=60, show_spinner=False)
def connection_status():
    try:
        p = fx.get_live_price("EUR_USD")
        if "error" in p:
            return False, p["error"]
        return True, f"OANDA demo connected. EUR/USD bid {p['bid']} / ask {p['ask']}"
    except Exception as e:
        return False, str(e)


ok, msg = connection_status()
if ok:
    st.caption(f"✅ {msg}")
else:
    st.error("Could not connect to OANDA: " + msg)
    acct = os.environ.get("OANDA_ACCOUNT_ID", "")
    hints = [
        "Use your **demo (fxTrade Practice)** details. Demo account IDs start with `101-`"
        + (f" (yours starts with `{acct[:4]}`)." if acct and not acct.startswith("101-") else "."),
        "Create the token while logged in to the **demo** account: My Account > Manage API Access.",
        "Paste only the token itself into Secrets, with no spaces. Then reboot the app.",
    ]
    st.markdown("**Things to check:**\n\n" + "\n".join("- " + h for h in hints))
    st.caption("The screens below will not work until this is fixed.")
st.caption("Educational only, not financial advice. Signals are simple rules and unproven: test on demo.")
st.caption("Engine version: " + str(getattr(fx, "VERSION", "OLD (upload the newest forex_ai.py)")))

tab_chat, tab_scan, tab_signal, tab_results = st.tabs(["💬 Chat", "🔍 Scan market", "🎯 One market", "📊 Results"])

# ---------- Chat ----------
with tab_chat:
    if "history" not in st.session_state:
        st.session_state.history = []
    if not st.session_state.history:
        st.info('Try: "What\'s the best setup right now?", "Analyze GBP/USD on H4", or "Any high-impact USD news this week?"')
    for m in st.session_state.history:
        with st.chat_message(m["role"]):
            show_ai(m["content"])
    prompt = st.chat_input("Ask about any market...")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt.replace("$", "\\$"))
        with st.chat_message("assistant"):
            with st.spinner("Checking the market..."):
                try:
                    answer, failed = fx.ask(st.session_state.history, prompt), False
                except Exception as e:
                    answer, failed = f"Error: {e}", True
            show_ai(answer)
        if not failed:
            st.session_state.history += [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]
    if st.session_state.history and st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()

# ---------- Scan ----------
with tab_scan:
    st.write(f"Scans {len(fx.WATCHLIST)} markets: forex pairs, gold, silver, indices and crypto.")
    tf = st.selectbox("Timeframe", TIMEFRAMES, index=2, key="scan_tf")
    if st.button("🔍 Scan whole market", type="primary"):
        with st.spinner("Scanning... this takes about a minute."):
            try:
                st.session_state.scan = fx.scan_market(tf)
                st.session_state.scan_comment = None
            except Exception as e:
                st.error(str(e))
    res = st.session_state.get("scan")
    if res:
        sigs = res["signals"]
        st.caption(
            f"{res['granularity']}: {res['scanned']} scanned, {len(sigs)} signals, "
            f"{res['no_trade_count']} no trade."
        )
        if res["skipped_unavailable"]:
            st.caption("Not available on your account (skipped): " + ", ".join(res["skipped_unavailable"]))
        if sigs:
            df = pd.DataFrame(
                [
                    {
                        "Market": s["instrument"],
                        "Signal": s["signal"],
                        "Score": s["score"],
                        "Entry": s["entry"],
                        "Stop-loss": s["sl"],
                        "Take-profit": s["tp"],
                        "RSI": s["rsi"],
                    }
                    for s in sigs
                ]
            )
            st.dataframe(df, hide_index=True)
            st.caption("Score ranks how clean the setup is. It is not a chance of winning.")
            if st.button("🤖 AI commentary on the top 3 (checks news)"):
                with st.spinner("Reading the economic calendar..."):
                    try:
                        st.session_state.scan_comment = fx.ask([], (
                            "Here are the top rule-based signals from my market scan. Check this week's economic "
                            "calendar for the currencies involved. For each signal, give 2-3 lines: what the setup "
                            "is, any news risk, and the main thing that would invalidate it. Keep it short.\n"
                            + json.dumps(sigs[:3])
                        ))
                    except Exception as e:
                        st.session_state.scan_comment = f"Error: {e}"
            if st.session_state.get("scan_comment"):
                show_ai(st.session_state.scan_comment)
        else:
            st.info("No signals right now. That is normal: waiting is part of trading.")

# ---------- One market ----------
with tab_signal:
    c1, c2 = st.columns(2)
    pick = c1.selectbox("Market", fx.WATCHLIST)
    tf2 = c2.selectbox("Timeframe", TIMEFRAMES, index=2, key="one_tf")
    custom = st.text_input("Or type another market (e.g. USD_ZAR)", "")
    if st.button("🎯 Get signal", type="primary"):
        with st.spinner("Analyzing..."):
            try:
                st.session_state.sig = fx.get_signal(custom.strip() or pick, tf2)
                st.session_state.sig_comment = None
            except Exception as e:
                st.session_state.sig = None
                st.error(str(e))
    sig = st.session_state.get("sig")
    if sig:
        title = f"{sig['instrument']} ({sig['granularity']})"
        if sig["signal"] == "BUY":
            st.success(f"BUY  {title}   setup score {sig['score']}/100")
        elif sig["signal"] == "SELL":
            st.error(f"SELL  {title}   setup score {sig['score']}/100")
        else:
            st.info(f"NO TRADE  {title}: {sig['reason']}")
        if sig["signal"] != "NO TRADE":
            m1, m2, m3 = st.columns(3)
            m1.metric("Entry", sig["entry"])
            m2.metric("Stop-loss", sig["sl"], help=sig["sl_distance"])
            m3.metric("Take-profit", sig["tp"], help=sig["tp_distance"])
            st.caption(
                f"Stop {sig['sl_distance']}, target {sig['tp_distance']}, risk:reward {sig['rr']}. "
                f"Trend {sig['trend']}, RSI {sig['rsi']}."
            )
        if st.button("🤖 Explain with AI (checks news)"):
            with st.spinner("Reading the economic calendar..."):
                try:
                    st.session_state.sig_comment = fx.ask([], (
                        "Here is a rule-based signal. Briefly explain it, check this week's economic calendar for "
                        "the currencies involved, and warn me about any news risk. Keep it short.\n" + json.dumps(sig)
                    ))
                except Exception as e:
                    st.session_state.sig_comment = f"Error: {e}"
        if st.session_state.get("sig_comment"):
            show_ai(st.session_state.sig_comment)

# ---------- Results ----------
with tab_results:
    st.write("Checks every logged signal against the candles that came after it: did it hit take-profit or stop-loss?")
    if st.button("📊 Check results", type="primary"):
        with st.spinner("Checking..."):
            try:
                st.session_state.results = fx.results_data() or "none"
            except Exception as e:
                st.session_state.results = None
                st.error(str(e))
    d = st.session_state.get("results")
    if d == "none":
        st.info("No signals logged yet. Run a scan first.")
    elif d:
        a, b, c = st.columns(3)
        a.metric("Signals", d["total"])
        b.metric("Wins / Losses", f"{d['wins']} / {d['losses']}")
        c.metric("Still open", d["open"])
        if d["win_rate"] is not None:
            st.metric("Win rate (closed trades)", f"{d['win_rate']:.0f}%", help="Net result in R below")
            st.write(f"**Net result: {d['net_r']:+.1f} R** (1 R = the amount risked on one trade)")
        st.dataframe(pd.DataFrame(list(reversed(d["rows"]))), hide_index=True)
        st.caption("Uses mid prices and ignores spread, so real results would be slightly worse.")
    if os.path.exists(fx.SIGNALS_FILE):
        with open(fx.SIGNALS_FILE, "rb") as fh:
            st.download_button("⬇️ Download signal log (CSV)", fh.read(), file_name="signals_log.csv", mime="text/csv")
    st.caption("On Streamlit Cloud the log is wiped when the app restarts. Download it to keep your history.")
