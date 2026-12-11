"""Results page (Person 2 / Team 2, task P2-4, feature F14).

Opened from app/main.py's sidebar, or on its own with:
    streamlit run app/results.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evaluation import metrics  # noqa: E402

RESULTS_CSV = os.path.join(ROOT, "results", "results.csv")
LABELS = {"green": "Green", "chrom": "CHROM", "pos": "POS"}
COLORS = {"green": "#2a9d8f", "chrom": "#e76f51", "pos": "#264653"}

LIMITS = """
**Limits of these results**
- **Small datasets:** 42 UBFC-rPPG videos and 60 PURE recordings from 10 people.
- **Little skin-tone variety:** both datasets are mostly lighter-skinned participants,
  so accuracy on darker skin is not known from these numbers.
- **Controlled lighting:** recordings were made indoors under steady light; real phone
  videos in homes or clinics will be harder.
- Reference values come from a fingertip oximeter, averaged over each recording.
- This is a research prototype, **not a medical or diagnostic tool**, and it is not
  clinically validated.
"""


@st.cache_data
def _load(path: str, mtime: float) -> pd.DataFrame:  # mtime busts the cache on new runs
    return metrics.load_results(path)


def _fmt(v, nd=2):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def bland_altman_fig(d: pd.DataFrame, method: str, qc: bool) -> go.Figure:
    d = d.dropna(subset=["est_bpm", "ref_bpm"])
    if qc:
        d = d[d["accepted"]]
    mean = (d["est_bpm"] + d["ref_bpm"]) / 2
    diff = d["est_bpm"] - d["ref_bpm"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=mean, y=diff, mode="markers",
        marker=dict(color=np.where(d["accepted"], COLORS[method], "lightgrey"), size=8,
                    line=dict(width=1, color="grey")),
        text=d["video_id"] + " (" + d["condition"] + ")",
        hovertemplate="%{text}<br>mean %{x:.1f} BPM<br>diff %{y:+.1f} BPM<extra></extra>"))
    if len(diff) > 1:
        bias, sd = diff.mean(), diff.std(ddof=1)
        for y, dash, name in [(bias, "solid", "bias"), (bias + 1.96 * sd, "dash", "+1.96 SD"),
                              (bias - 1.96 * sd, "dash", "−1.96 SD")]:
            fig.add_hline(y=y, line_dash=dash, line_color="black",
                          annotation_text=f"{name}: {y:+.1f}", annotation_position="right")
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
                      xaxis_title="Mean of estimate and reference (BPM)",
                      yaxis_title="Estimate − reference (BPM)")
    return fig


def render():
    st.title("FaceVitals AI — Evaluation results")
    st.caption("Accuracy of pulse-rate estimates against reference oximeter readings on "
               "public datasets (UBFC-rPPG, PURE). Research prototype, not a medical device.")

    if not os.path.exists(RESULTS_CSV):
        st.info("No results yet. Run `python -m evaluation.run_eval --run-id run1` first.")
        st.markdown(LIMITS)
        return

    df = _load(RESULTS_CSV, os.path.getmtime(RESULTS_CSV))
    all_ids = metrics.run_ids(df, allow_placeholder=True)
    real_ids = metrics.run_ids(df)
    default = all_ids.index(real_ids[0]) if real_ids else 0

    c1, c2 = st.columns(2)
    run_id = c1.selectbox("Evaluation run", all_ids, index=default)
    methods = [m for m in metrics.METHODS if m in set(df["method"])]
    method = c2.selectbox("Method", methods, format_func=LABELS.get,
                          index=methods.index("pos") if "pos" in methods else 0)
    if run_id.startswith(metrics.PLACEHOLDER_PREFIX):
        st.warning("This is a **placeholder run with fake BPM values**. "
                   "It only tests the page; do not report these numbers.")

    cur = df[df["run_id"] == run_id]
    summ = metrics.summary(cur)

    # ---- headline numbers for the chosen method ------------------------------
    st.subheader(f"{LABELS[method]} — headline accuracy")
    row_off = summ[(summ["method"] == method) & (summ["subset"] == "all / no QC")].iloc[0]
    row_on = summ[(summ["method"] == method) & (summ["subset"] == "all / QC on")].iloc[0]
    k = st.columns(4)
    k[0].metric("MAE (QC on)", f"{_fmt(row_on['mae'])} BPM",
                delta=None if np.isnan(row_on["mae"]) or np.isnan(row_off["mae"])
                else f"{row_on['mae'] - row_off['mae']:+.2f} vs QC off", delta_color="inverse")
    k[1].metric("RMSE (QC on)", f"{_fmt(row_on['rmse'])} BPM")
    k[2].metric("Correlation r", _fmt(row_on["r"]))
    k[3].metric("Rejected by QC", f"{row_on['rejection_rate'] * 100:.0f}%")

    # ---- error table ----------------------------------------------------------
    st.subheader("Error table, all methods")
    show = summ.rename(columns={"method": "Method", "subset": "Subset", "n": "n",
                                "mae": "MAE", "rmse": "RMSE", "r": "r",
                                "ba_bias": "BA bias", "ba_lower": "BA lower",
                                "ba_upper": "BA upper", "rejection_rate": "Rejected"})
    show["Method"] = show["Method"].map(LABELS)
    show["Rejected"] = (show["Rejected"] * 100).round(0).astype(int).astype(str) + "%"
    st.dataframe(show.round(2), hide_index=True, use_container_width=True)
    st.caption("BPM throughout. BA = Bland–Altman: bias is the average of (estimate − reference); "
               "lower/upper are the 95 % limits of agreement (bias ± 1.96 SD).")

    # ---- Bland-Altman ----------------------------------------------------------
    st.subheader(f"Bland–Altman plot — {LABELS[method]}")
    qc = st.toggle("Only recordings accepted by the quality check", value=False)
    st.plotly_chart(bland_altman_fig(cur[cur["method"] == method], method, qc),
                    use_container_width=True)
    st.caption("Each dot is one video. Grey dots were rejected by the quality check.")

    # ---- quality-check comparison (F12) -----------------------------------------
    st.subheader("Effect of the quality check")
    qc_tab = summ[summ["subset"].isin(["all / no QC", "all / QC on"])]
    fig = go.Figure()
    for sub, op in [("all / no QC", 0.45), ("all / QC on", 1.0)]:
        s = qc_tab[qc_tab["subset"] == sub]
        fig.add_bar(x=s["method"].map(LABELS), y=s["mae"], name=sub.split(" / ")[1], opacity=op,
                    marker_color=[COLORS[m] for m in s["method"]],
                    text=s["mae"].round(1), textposition="outside")
    fig.update_layout(barmode="group", height=360, yaxis_title="MAE (BPM)",
                      margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

    # ---- condition analysis (F11) ---------------------------------------------
    st.subheader("Still versus moving heads (PURE)")
    cond = metrics.by_condition(cur)
    if cond.empty:
        st.info("No PURE results in this run.")
    else:
        per = cond[~cond["condition"].str.startswith("ALL ")]
        fig = go.Figure()
        for m in methods:
            s = per[per["method"] == m]
            fig.add_bar(x=s["condition"], y=s["mae"], name=LABELS[m], marker_color=COLORS[m])
        fig.update_layout(barmode="group", height=360, yaxis_title="MAE (BPM)",
                          margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
        grp = cond[cond["condition"].str.startswith("ALL ")].pivot(
            index="method", columns="group", values="mae").rename(index=LABELS)
        st.dataframe(grp.round(2), use_container_width=True)

    # ---- repeatability (F13) ----------------------------------------------------
    st.subheader("Repeatability")
    others = [r for r in all_ids if r != run_id]
    if not others:
        st.info("Only one run. Run the evaluation again with a new `--run-id` to check repeatability.")
    else:
        other = st.selectbox("Compare with run", others)
        _, info = metrics.repeatability(df, run_id, other)
        if info["fully_repeatable"]:
            st.success(f"All {info['rows_compared']} rows identical between "
                       f"'{run_id}' and '{other}'.")
        else:
            st.error(f"{info['identical_rows']} of {info['rows_compared']} rows identical; "
                     f"{info['rows_missing']} rows only in one run; "
                     f"largest BPM difference {_fmt(info['max_bpm_diff'])}.")

    # ---- limits --------------------------------------------------------------
    st.divider()
    st.info(LIMITS)

    with st.expander("Raw results for this run"):
        st.dataframe(cur.drop(columns=["error", "abs_error"]), hide_index=True,
                     use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="FaceVitals AI — Results", layout="wide")
    render()
