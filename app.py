# Aviator Breakout Analyzer (Streamlit)
# Upload your Aviator history (CSV) to analyze breakout points.
# For educational and visualization purposes only.

import streamlit as st
import pandas as pd
import numpy as np
from scipy.signal import find_peaks
import altair as alt

st.set_page_config(page_title="Aviator Breakout Analyzer", layout="wide")

st.title("✈️ Aviator — Breakout Points Analyzer (Non-Predictive)")
st.markdown("""
This app analyzes historical Aviator-style game multipliers to identify **breakout** events —
large or sudden jumps in multipliers relative to recent rounds.

**Note:** This tool is descriptive only — it **does not** predict future rounds.
""")

st.sidebar.header("Upload & Parameters")
uploaded_file = st.sidebar.file_uploader("Upload CSV (must include 'multiplier' column)", type=["csv"])
show_example = st.sidebar.checkbox("Use synthetic example data", value=False)
ma_window = st.sidebar.number_input("Rolling window size (rounds)",  value=50, min_value=1)
std_mult = st.sidebar.number_input("Breakout threshold (MA + k × STD)", value=3.0, min_value=0.1, step=0.1)
ratio_thresh = st.sidebar.number_input("Sudden-change ratio threshold", value=2.0, min_value=1.0, step=0.1)
min_peak = st.sidebar.number_input("Min multiplier to mark peak", value=2.0, step=0.1)
peak_distance = st.sidebar.number_input("Min rounds between peaks", value=5, step=1)

def load_example(n=1000, seed=1):
    rng = np.random.default_rng(seed)
    base = rng.exponential(scale=1.2, size=n) + 0.5
    for loc in rng.choice(np.arange(50, n-50), size=8, replace=False):
        base[loc] = base[loc] + rng.exponential(scale=8.0)
    return pd.DataFrame({"round_index": np.arange(len(base)), "multiplier": np.round(base, 3)})

if uploaded_file is None and show_example:
    df = load_example()
    st.info("Using synthetic example data — upload your CSV for real results.")
elif uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    st.warning("Upload a CSV or select example data.")
    st.stop()

df.columns = [c.lower() for c in df.columns]
if "multiplier" not in df.columns:
    st.error("CSV must contain a 'multiplier' column.")
    st.stop()
df["multiplier"] = pd.to_numeric(df["multiplier"], errors="coerce")
df.dropna(subset=["multiplier"], inplace=True)
df["round_index"] = np.arange(len(df))

df["mean"] = df["multiplier"].rolling(ma_window, min_periods=1).mean()
df["std"] = df["multiplier"].rolling(ma_window, min_periods=1).std().fillna(0)
df["zscore"] = (df["multiplier"] - df["mean"]) / df["std"].replace(0, np.nan)

df["by_std"] = df["multiplier"] > (df["mean"] + std_mult * df["std"])
df["change_ratio"] = df["multiplier"] / df["multiplier"].shift(1)
df["by_ratio"] = df["change_ratio"] >= ratio_thresh
peaks, _ = find_peaks(df["multiplier"].values, height=min_peak, distance=peak_distance)
df["is_peak"] = df.index.isin(peaks)
df["breakout"] = df[["by_std", "by_ratio", "is_peak"]].any(axis=1)

st.subheader("📊 Multiplier Timeline")
base = alt.Chart(df).encode(x="round_index:Q")
line = base.mark_line(color="steelblue").encode(y="multiplier:Q", tooltip=["round_index","multiplier"])
mean_line = base.mark_line(strokeDash=[4,2], color="orange").encode(y="mean:Q")
points = base.mark_circle(size=60).encode(
    y="multiplier:Q",
    color=alt.condition("datum.breakout", alt.value("red"), alt.value("gray")),
    tooltip=["round_index","multiplier","zscore"]
)
st.altair_chart((line + mean_line + points).interactive(), use_container_width=True)

st.sidebar.header("Quick Stats")
st.sidebar.metric("Rounds", len(df))
st.sidebar.metric("Breakouts", int(df["breakout"].sum()))
st.sidebar.metric("Max Multiplier", round(df["multiplier"].max(), 3))

st.subheader("🚨 Detected Breakouts")
if df["breakout"].any():
    st.dataframe(df[df["breakout"]][["round_index","multiplier","mean","std","zscore","change_ratio"]].round(3))
else:
    st.info("No breakouts found — try lowering thresholds or window size.")

st.subheader("📈 Distribution of Multipliers")
hist = alt.Chart(df).mark_bar().encode(
    alt.X("multiplier", bin=alt.Bin(maxbins=60)),
    y="count()"
)
st.altair_chart(hist, use_container_width=True)

st.markdown("---")
st.caption("For analysis and  educational use only. This app does not predict future outcomes.")
