"""
Momentum & Volume Monitor — dual timeframe
-------------------------------------------------
Run:
    pip install streamlit yfinance pandas numpy altair requests lxml
    streamlit run ndx_momentum_monitor.py

Timeframes
----------
1) Intraday: 5-minute candles for short-term session momentum and volume.
   Yahoo Finance limits 5-minute history to approximately 60 days; this app
   requests 30 days to leave a safety margin.
2) Intra-week: 1-hour candles for multi-session / intra-week momentum.
   Yahoo Finance generally permits up to approximately 730 days of hourly data;
   this app requests 730 days.

Each timeframe is analysed independently. SMA, relative-strength and volume
lookbacks are expressed in bars for the selected timeframe. The daily SMA
filter is calculated from completed daily closes derived from the hourly feed.

Volume:
- RVOL (bar): current bar volume / historical average for the same session slot.
  The live bar is time-prorated.
- RVOL (session): cumulative volume for the current session / expected
  cumulative volume through the current session slot.
- CMF and Up-Volume % measure buying/selling pressure over the selected window.

Yahoo Finance intraday data can be delayed, incomplete, or unavailable for
some symbols. Signals are screening outputs, not trade recommendations.
"""

from datetime import datetime
import warnings

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="Momentum & Volume Monitor",
    layout="wide",
    page_icon="📈",
)

NY = "America/New_York"
BENCH = "QQQ"

# Keep the original supplied universe. Edit this list or enable the Wikipedia
# constituent refresh in the sidebar to use the current Nasdaq-100 members.
FALLBACK_NDX = list(dict.fromkeys("""
BTC-USD ETH-USD SOL-USD HYPE32196-USD NEAR-USD ONDO-USD ARB11841-USD AVAX-USD
COIN HOOD CRCL
IWM QQQ SPY IBIT
""".split()))

SIGNAL_COLORS = {
    "✅ Confirmed Long": "#16a34a",
    "⚠️ Unconfirmed Long": "#eab308",
    "Neutral": "#9ca3af",
    "⚠️ Unconfirmed Weakness": "#f97316",
    "🔻 Confirmed Weakness": "#dc2626",
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data(ttl=45, show_spinner=False)
def load_data(tickers: tuple, interval: str, period: str):
    """Download one timeframe in a batch and return {ticker: OHLCV DataFrame}."""
    if not tickers:
        return {}

    raw = yf.download(
        tickers=list(tickers),
        period=period,
        interval=interval,
        group_by="ticker",
        auto_adjust=True,
        prepost=False,
        threads=True,
        progress=False,
    )

    if raw is None or raw.empty:
        return {}

    fields = ["Open", "High", "Low", "Close", "Volume"]
    out = {}

    for ticker in tickers:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                # yfinance may return either (ticker, field) or (field, ticker).
                if ticker in raw.columns.get_level_values(0):
                    d = raw[ticker][fields].copy()
                elif ticker in raw.columns.get_level_values(-1):
                    d = raw.xs(ticker, axis=1, level=-1)[fields].copy()
                else:
                    continue
            else:
                # Single ticker download sometimes has flat columns.
                if len(tickers) != 1:
                    continue
                d = raw[fields].copy()

            d = d.dropna(subset=["Close"])
            if d.empty:
                continue

            idx = pd.DatetimeIndex(d.index)
            if idx.tz is None:
                idx = idx.tz_localize("UTC")
            d.index = idx.tz_convert(NY)
            d = d[~d.index.duplicated(keep="last")].sort_index()
            d["Volume"] = pd.to_numeric(d["Volume"], errors="coerce").fillna(0)
            for col in ["Open", "High", "Low", "Close"]:
                d[col] = pd.to_numeric(d[col], errors="coerce")
            out[ticker] = d.dropna(subset=["Open", "High", "Low", "Close"])
        except (KeyError, TypeError, ValueError):
            continue

    return out


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_constituents():
    """Best-effort Nasdaq-100 constituent refresh from Wikipedia."""
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/Nasdaq-100")
        for table in tables:
            cols = [str(c).strip().lower() for c in table.columns]
            if "ticker" in cols:
                col = table.columns[cols.index("ticker")]
                symbols = table[col].astype(str).str.replace(".", "-", regex=False).tolist()
                symbols = [s.strip() for s in symbols if s.strip() and s.lower() != "nan"]
                if len(symbols) >= 80:
                    return list(dict.fromkeys(symbols))
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------
def _bar_duration(interval: str) -> pd.Timedelta:
    return pd.Timedelta(minutes=5) if interval == "5m" else pd.Timedelta(hours=1)


def _session_end(ts: pd.Timestamp, interval: str) -> pd.Timestamp:
    # US regular equity session. Crypto trades continuously; using the same
    # calendar-day session convention is a practical volume-slot baseline.
    day_end = ts.normalize() + pd.Timedelta(hours=16)
    return min(ts + _bar_duration(interval), day_end)


def analyze(ticker, source_df, bench_ret, p):
    df = source_df.copy()
    min_bars = max(p["slow"], p["rs_bars"]) + 10
    if len(df) < min_bars:
        return None

    df["date"] = df.index.date
    df["slot"] = df.groupby("date").cumcount()
    close = df["Close"]

    sma_fast = close.rolling(p["fast"], min_periods=p["fast"]).mean()
    sma_slow = close.rolling(p["slow"], min_periods=p["slow"]).mean()
    px = float(close.iloc[-1])

    daily_close = df.groupby("date")["Close"].last()
    daily_sma = daily_close.rolling(p["daily"], min_periods=p["daily"]).mean().iloc[-1]
    last_date = df["date"].iloc[-1]
    prior_daily = daily_close[daily_close.index < last_date]
    chg = px / prior_daily.iloc[-1] - 1 if len(prior_daily) else np.nan

    n = p["rs_bars"]
    rs = (px / close.iloc[-1 - n] - 1) - bench_ret
    valid_fast = sma_fast.dropna()
    slope = valid_fast.iloc[-1] / valid_fast.iloc[-7] - 1 if len(valid_fast) >= 7 else np.nan

    # Choose current in-progress bar or the last fully completed bar.
    last_pos = len(df) - 1
    ts = df.index[last_pos]
    now = pd.Timestamp.now(tz=NY)
    end = _session_end(ts, p["interval"])
    live = bool(ts <= now < end)
    pos = last_pos
    frac = 1.0
    if live:
        if p["basis"] == "Last completed bar":
            pos = last_pos - 1
        else:
            elapsed = (now - ts).total_seconds()
            duration = max((end - ts).total_seconds(), 1)
            frac = float(np.clip(elapsed / duration, 0.10, 1.0))

    if pos < 0:
        return None

    ref = df.iloc[pos]
    ref_date, ref_slot = ref["date"], int(ref["slot"])

    dates = list(dict.fromkeys(df["date"]))
    prior_sessions = [d for d in dates if d < ref_date][-p["vol_days"]:]
    hist = df[df["date"].isin(prior_sessions)]
    pivot = hist.pivot_table(index="date", columns="slot", values="Volume", aggfunc="mean")
    if pivot.empty:
        return None

    all_slot_avg = float(np.nanmean(pivot.to_numpy()))
    same_slot_avg = float(pivot[ref_slot].mean()) if ref_slot in pivot.columns else np.nan
    if not np.isfinite(same_slot_avg) or same_slot_avg <= 0:
        same_slot_avg = all_slot_avg
    baseline = same_slot_avg if p["same_slot"] else all_slot_avg

    bar_vol = float(ref["Volume"])
    rvol_bar = bar_vol / (baseline * frac) if baseline > 0 else np.nan

    session_rows = df[(df["date"] == ref_date) & (df["slot"] <= ref_slot)]
    session_cum = float(session_rows["Volume"].sum())
    prior_slots = pivot.loc[:, pivot.columns < ref_slot]
    expected_before = float(prior_slots.sum(axis=1).mean()) if not prior_slots.empty else 0.0
    expected_session = expected_before + frac * same_slot_avg
    rvol_session = session_cum / expected_session if expected_session > 0 else np.nan

    window = df.iloc[max(0, pos - p["cmf"] + 1):pos + 1]
    high_low = (window["High"] - window["Low"]).replace(0, np.nan)
    money_flow_multiplier = (
        ((window["Close"] - window["Low"]) - (window["High"] - window["Close"]))
        / high_low
    ).fillna(0)
    total_volume = float(window["Volume"].sum())
    cmf = float((money_flow_multiplier * window["Volume"]).sum() / total_volume) if total_volume > 0 else np.nan
    up_volume = (
        float(window.loc[window["Close"] > window["Open"], "Volume"].sum() / total_volume)
        if total_volume > 0 else np.nan
    )

    latest_fast = float(sma_fast.iloc[-1])
    latest_slow = float(sma_slow.iloc[-1])

    return {
        "Ticker": ticker,
        "Price": px,
        "Chg %": chg * 100,
        "p_fast": (px / latest_fast - 1) * 100 if latest_fast else np.nan,
        "p_slow": (px / latest_slow - 1) * 100 if latest_slow else np.nan,
        "spread": (latest_fast / latest_slow - 1) * 100 if latest_slow else np.nan,
        "slope": slope * 100 if pd.notna(slope) else np.nan,
        "d_dist": (px / daily_sma - 1) * 100 if pd.notna(daily_sma) and daily_sma else np.nan,
        "rs": rs * 100,
        "Bar Vol": bar_vol,
        "Avg Bar Vol": baseline,
        "RVOL (bar)": rvol_bar,
        "RVOL (session)": rvol_session,
        "CMF": cmf,
        "Up-Vol %": up_volume * 100 if pd.notna(up_volume) else np.nan,
        "trend_up": bool(px > latest_fast > latest_slow),
        "trend_dn": bool(px < latest_fast < latest_slow),
        "live": live,
        "last_bar": ts,
    }


def build_table(data, params):
    benchmark = data.get(BENCH)
    if benchmark is None or len(benchmark) <= params["rs_bars"] + 1:
        return None

    bench_close = benchmark["Close"]
    bench_return = bench_close.iloc[-1] / bench_close.iloc[-1 - params["rs_bars"]] - 1

    rows = []
    for ticker, frame in data.items():
        if ticker == BENCH:
            continue
        row = analyze(ticker, frame, bench_return, params)
        if row is not None:
            rows.append(row)

    if not rows:
        return None

    result = pd.DataFrame(rows)
    factors = ["p_fast", "p_slow", "spread", "slope", "d_dist", "rs"]
    z = (result[factors] - result[factors].mean()) / result[factors].std(ddof=0).replace(0, np.nan)
    raw = z.clip(-3, 3).mean(axis=1, skipna=True)
    raw_std = raw.std(ddof=0)
    result["Mom Z"] = (raw - raw.mean()) / raw_std if raw_std and np.isfinite(raw_std) else 0.0

    volume_ok = result["RVOL (session)"] >= params["rvol_thr"]
    buying = (result["CMF"] > 0) & (result["Up-Vol %"] > 50)
    selling = (result["CMF"] < 0) & (result["Up-Vol %"] < 50)
    long_price = (result["Mom Z"] > 0) & result["trend_up"]
    short_price = (result["Mom Z"] < 0) & result["trend_dn"]

    result["Signal"] = np.select(
        [long_price & volume_ok & buying, long_price,
         short_price & volume_ok & selling, short_price],
        ["✅ Confirmed Long", "⚠️ Unconfirmed Long",
         "🔻 Confirmed Weakness", "⚠️ Unconfirmed Weakness"],
        default="Neutral",
    )
    return result.sort_values("Mom Z", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
def show_df(frame, **kwargs):
    try:
        st.dataframe(frame, width="stretch", hide_index=True, **kwargs)
    except TypeError:
        st.dataframe(frame, use_container_width=True, hide_index=True, **kwargs)


def show_chart(chart):
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


COLCFG = {
    "Price": st.column_config.NumberColumn(format="$%.2f"),
    "Chg %": st.column_config.NumberColumn(format="%+.2f%%"),
    "Mom Z": st.column_config.NumberColumn(format="%+.2f"),
    "vs SMA fast %": st.column_config.NumberColumn(format="%+.2f%%"),
    "vs SMA slow %": st.column_config.NumberColumn(format="%+.2f%%"),
    "SMA spread %": st.column_config.NumberColumn(format="%+.2f%%"),
    "SMA slope %": st.column_config.NumberColumn(format="%+.2f%%"),
    "vs Daily SMA %": st.column_config.NumberColumn(format="%+.2f%%"),
    "RS vs QQQ %": st.column_config.NumberColumn(format="%+.2f%%"),
    "Bar Vol": st.column_config.NumberColumn(format="%d"),
    "Avg Bar Vol": st.column_config.NumberColumn(format="%d"),
    "RVOL (bar)": st.column_config.NumberColumn(format="%.2fx"),
    "RVOL (session)": st.column_config.NumberColumn(format="%.2fx"),
    "CMF": st.column_config.NumberColumn(format="%+.2f"),
    "Up-Vol %": st.column_config.NumberColumn(format="%.0f%%"),
}

RENAME = {
    "p_fast": "vs SMA fast %",
    "p_slow": "vs SMA slow %",
    "spread": "SMA spread %",
    "slope": "SMA slope %",
    "d_dist": "vs Daily SMA %",
    "rs": "RS vs QQQ %",
}


def drilldown(data, ticker, params):
    frame = data[ticker].tail(180).copy()
    frame["SMA fast"] = data[ticker]["Close"].rolling(params["fast"]).mean().tail(180)
    frame["SMA slow"] = data[ticker]["Close"].rolling(params["slow"]).mean().tail(180)
    frame["bar"] = np.arange(len(frame))
    frame["time"] = frame.index.strftime("%m-%d %H:%M")
    long = frame.melt(
        id_vars=["bar", "time"],
        value_vars=["Close", "SMA fast", "SMA slow"],
        var_name="series",
        value_name="value",
    )

    price_chart = alt.Chart(long).mark_line().encode(
        x=alt.X("bar:Q", axis=None),
        y=alt.Y("value:Q", scale=alt.Scale(zero=False), title="Price"),
        color=alt.Color(
            "series:N",
            scale=alt.Scale(
                domain=["Close", "SMA fast", "SMA slow"],
                range=["#e5e7eb", "#38bdf8", "#f59e0b"],
            ),
        ),
        tooltip=["time", "series", alt.Tooltip("value:Q", format=".2f")],
    ).properties(height=260)

    volume_chart = alt.Chart(frame).mark_bar().encode(
        x=alt.X("bar:Q", title=f"{params['interval']} bars (oldest to newest)"),
        y=alt.Y("Volume:Q", title="Volume"),
        color=alt.condition(
            alt.datum.Close >= alt.datum.Open,
            alt.value("#16a34a"),
            alt.value("#dc2626"),
        ),
        tooltip=["time", "Volume"],
    ).properties(height=110)

    show_chart(alt.vconcat(price_chart, volume_chart).resolve_scale(x="shared"))


# ---------------------------------------------------------------------------
# Sidebar / timeframe configuration
# ---------------------------------------------------------------------------
st.title("📈 Momentum & Volume Monitor")
st.caption("5-minute intraday scan + 1-hour intra-week scan. Each timeframe has independent signals.")

with st.sidebar:
    st.header("Universe")
    use_wiki = st.checkbox("Refresh Nasdaq-100 constituents from Wikipedia", value=False)
    st.caption("The fallback list below is the original supplied mixed-asset watchlist.")

    st.header("Shared settings")
    z_threshold = st.slider("Standout threshold (|Mom Z|)", 0.5, 3.0, 1.0, 0.1)
    basis = st.radio("Current-bar basis", ["Current bar (time-prorated)", "Last completed bar"])
    same_slot = st.checkbox("Compare volume with same session slot", value=True)
    refresh_auto = st.checkbox("Auto-refresh", value=True)
    refresh_seconds = st.slider("Refresh interval (seconds)", 30, 300, 60, 10)
    if st.button("Refresh data now"):
        st.cache_data.clear()

    st.divider()
    st.header("5-minute settings")
    fast_5 = st.number_input("Fast SMA (5m bars)", 3, 100, 12, key="fast5")
    slow_5 = st.number_input("Slow SMA (5m bars)", 5, 300, 36, key="slow5")
    rs_5 = st.number_input("Relative strength lookback (5m bars)", 5, 300, 78, key="rs5")
    cmf_5 = st.slider("CMF / Up-Vol window (5m bars)", 5, 60, 14, key="cmf5")
    vol_days_5 = st.slider("5m volume baseline (sessions)", 5, 30, 15, key="vdays5")
    rvol_confirm_5 = st.slider("5m session RVOL confirmation", 0.5, 3.0, 1.0, 0.1, key="rvol5")
    rvol_list_5 = st.slider("5m bar RVOL list threshold", 1.0, 5.0, 1.5, 0.1, key="rvolbar5")

    st.divider()
    st.header("1-hour settings")
    fast_1h = st.number_input("Fast SMA (1h bars)", 3, 100, 5, key="fast1h")
    slow_1h = st.number_input("Slow SMA (1h bars)", 5, 300, 20, key="slow1h")
    rs_1h = st.number_input("Relative strength lookback (1h bars)", 5, 500, 35, key="rs1h")
    cmf_1h = st.slider("CMF / Up-Vol window (1h bars)", 5, 60, 14, key="cmf1h")
    vol_days_1h = st.slider("1h volume baseline (sessions)", 5, 60, 20, key="vdays1h")
    rvol_confirm_1h = st.slider("1h session RVOL confirmation", 0.5, 3.0, 1.0, 0.1, key="rvol1h")
    rvol_list_1h = st.slider("1h bar RVOL list threshold", 1.0, 5.0, 1.5, 0.1, key="rvolbar1h")

universe = (fetch_constituents() if use_wiki else None) or FALLBACK_NDX
universe = list(dict.fromkeys([t for t in universe if t != BENCH] + [BENCH]))

TIMEFRAMES = {
    "5-minute intraday": {
        "interval": "5m", "period": "30d",
        "fast": int(fast_5), "slow": int(slow_5), "rs_bars": int(rs_5),
        "cmf": int(cmf_5), "vol_days": int(vol_days_5),
        "rvol_thr": float(rvol_confirm_5), "rvol_list": float(rvol_list_5),
        "basis": basis, "same_slot": same_slot,
        "daily": 20,
    },
    "1-hour intra-week": {
        "interval": "1h", "period": "730d",
        "fast": int(fast_1h), "slow": int(slow_1h), "rs_bars": int(rs_1h),
        "cmf": int(cmf_1h), "vol_days": int(vol_days_1h),
        "rvol_thr": float(rvol_confirm_1h), "rvol_list": float(rvol_list_1h),
        "basis": basis, "same_slot": same_slot,
        "daily": 20,
    },
}

for label, params in TIMEFRAMES.items():
    if params["fast"] >= params["slow"]:
        st.sidebar.error(f"{label}: fast SMA must be shorter than slow SMA.")
        st.stop()


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
def render_dashboard(label, params):
    interval = params["interval"]
    with st.spinner(f"Downloading {interval} candles from Yahoo Finance..."):
        data = load_data(tuple(universe), interval, params["period"])

    table = build_table(data, params) if data else None
    if table is None or table.empty:
        st.error(
            f"No usable {interval} data returned. Yahoo may have rate-limited the request, "
            "or the benchmark / symbols may not have data for this interval."
        )
        return

    is_live = bool(table["live"].mean() > 0.5)
    last_bar = table["last_bar"].max()
    market_status = "🟢 Current bar in progress" if is_live else "⚪ Showing latest available bar"
    st.caption(
        f"{market_status} | last bar: {last_bar:%Y-%m-%d %H:%M} ET | "
        f"updated {datetime.now():%H:%M:%S} | {len(table)} symbols | "
        f"Yahoo intraday data may be delayed"
    )

    above_volume = table[table["RVOL (bar)"] > params["rvol_list"]]
    metrics = st.columns(5)
    metrics[0].metric("Above fast SMA", f"{(table['p_fast'] > 0).mean():.0%}")
    metrics[1].metric("Above daily SMA", f"{(table['d_dist'] > 0).mean():.0%}")
    metrics[2].metric("Confirmed longs", int((table["Signal"] == "✅ Confirmed Long").sum()))
    metrics[3].metric("Confirmed weakness", int((table["Signal"] == "🔻 Confirmed Weakness").sum()))
    metrics[4].metric(f"RVOL > {params['rvol_list']:.1f}x", len(above_volume))

    display = table.rename(columns=RENAME)
    price_columns = [
        "Ticker", "Price", "Chg %", "Mom Z", "vs SMA fast %", "vs SMA slow %",
        "SMA spread %", "SMA slope %", "vs Daily SMA %", "RS vs QQQ %",
        "RVOL (session)", "CMF", "Up-Vol %", "Signal",
    ]
    volume_columns = [
        "Ticker", "Price", "Chg %", "Bar Vol", "Avg Bar Vol",
        "RVOL (bar)", "RVOL (session)", "CMF", "Up-Vol %", "Mom Z", "Signal",
    ]

    leaders_tab, volume_tab, drill_tab, full_tab = st.tabs([
        "🏆 Momentum Standouts", "📊 Relative Volume", "🔍 Ticker Drilldown", "🗂 Full Universe"
    ])

    with leaders_tab:
        leaders = display[display["Mom Z"] >= z_threshold]
        laggards = display[display["Mom Z"] <= -z_threshold].sort_values("Mom Z")
        left, right = st.columns(2)
        with left:
            st.subheader(f"Leaders (Z ≥ {z_threshold:.1f}) — {len(leaders)}")
            show_df(leaders[price_columns], column_config=COLCFG)
        with right:
            st.subheader(f"Laggards (Z ≤ -{z_threshold:.1f}) — {len(laggards)}")
            show_df(laggards[price_columns], column_config=COLCFG)

        st.subheader("Momentum versus session-relative volume")
        scatter_data = table.dropna(subset=["Mom Z", "RVOL (session)"])
        points = alt.Chart(scatter_data).mark_circle(size=90, opacity=0.85).encode(
            x=alt.X("Mom Z:Q", title="Momentum Z"),
            y=alt.Y("RVOL (session):Q", title="Relative volume (session, time-adjusted)"),
            color=alt.Color(
                "Signal:N",
                scale=alt.Scale(domain=list(SIGNAL_COLORS), range=list(SIGNAL_COLORS.values())),
            ),
            tooltip=[
                "Ticker", alt.Tooltip("Mom Z:Q", format="+.2f"),
                alt.Tooltip("RVOL (session):Q", format=".2f"), "Signal",
            ],
        )
        labels = alt.Chart(scatter_data[scatter_data["Mom Z"].abs() >= z_threshold]).mark_text(
            dy=-9, fontSize=10, color="#d1d5db"
        ).encode(x="Mom Z:Q", y="RVOL (session):Q", text="Ticker")
        horizontal = alt.Chart(pd.DataFrame({"y": [params["rvol_thr"]]})).mark_rule(
            strokeDash=[4, 4], color="#6b7280"
        ).encode(y="y:Q")
        vertical = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
            strokeDash=[4, 4], color="#6b7280"
        ).encode(x="x:Q")
        show_chart((points + labels + horizontal + vertical).properties(height=400).interactive())

    with volume_tab:
        st.subheader(
            f"Symbols with {interval} bar RVOL above {params['rvol_list']:.1f}x"
        )
        signal_options = list(SIGNAL_COLORS)
        selected_signals = st.multiselect(
            "Filter by signal", signal_options, default=signal_options, key=f"signals_{interval}"
        )
        filtered = display[
            (display["RVOL (bar)"] > params["rvol_list"])
            & display["Signal"].isin(selected_signals)
        ].sort_values("RVOL (bar)", ascending=False)
        show_df(filtered[volume_columns], column_config=COLCFG)
        st.caption(
            "Bar RVOL compares the latest bar with the historical average for the same "
            "session slot. An in-progress candle is time-prorated."
        )

    with drill_tab:
        selected_ticker = st.selectbox(
            "Ticker", table["Ticker"].tolist(), key=f"drill_{interval}"
        )
        row = table[table["Ticker"] == selected_ticker].iloc[0]
        cards = st.columns(5)
        cards[0].metric("Price", f"${row['Price']:.2f}", f"{row['Chg %']:+.2f}%")
        cards[1].metric("Mom Z", f"{row['Mom Z']:+.2f}")
        cards[2].metric("Bar RVOL", f"{row['RVOL (bar)']:.2f}x")
        cards[3].metric("CMF", f"{row['CMF']:+.2f}")
        cards[4].metric("Signal", row["Signal"])
        drilldown(data, selected_ticker, params)

    with full_tab:
        full_columns = price_columns[:-1] + [
            "Bar Vol", "Avg Bar Vol", "RVOL (bar)", "Signal"
        ]
        show_df(display[full_columns], column_config=COLCFG)
        st.download_button(
            f"Download {interval} CSV",
            display.drop(columns=["last_bar"]).to_csv(index=False),
            file_name=f"momentum_{interval}_{datetime.now():%Y%m%d_%H%M}.csv",
            mime="text/csv",
            key=f"csv_{interval}",
        )


def dashboard():
    intraday_tab, intraweek_tab = st.tabs([
        "⚡ 5m — Short-term intraday", "🕒 1h — Intra-week"
    ])
    with intraday_tab:
        st.markdown("**5-minute candles** — captures opening drives, intraday momentum shifts and short-term volume surges.")
        render_dashboard("5-minute intraday", TIMEFRAMES["5-minute intraday"])
    with intraweek_tab:
        st.markdown("**Hourly candles** — filters intraday noise and tracks multi-session momentum and relative strength.")
        render_dashboard("1-hour intra-week", TIMEFRAMES["1-hour intra-week"])


if hasattr(st, "fragment"):
    st.fragment(run_every=(refresh_seconds if refresh_auto else None))(dashboard)()
else:
    dashboard()
    if refresh_auto:
        st.info("For timer-based refresh, upgrade Streamlit to version 1.37 or later.")
