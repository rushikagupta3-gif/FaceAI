"""Saved charts for the README (Person 2 / Team 2, task P2-3).

    bland_altman_<method>.png   one Bland-Altman plot per method
    error_by_method.png         MAE per method, quality check off vs on
    error_by_condition.png      MAE per PURE condition and method
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METHODS = ["green", "chrom", "pos"]
COLORS = {"green": "#2a9d8f", "chrom": "#e76f51", "pos": "#264653"}
LABELS = {"green": "Green", "chrom": "CHROM", "pos": "POS"}


def bland_altman(df: pd.DataFrame, method: str, path: str | None = None, ax=None):
    """Mean of (est, ref) on x, difference est - ref on y, bias and 95 % limits."""
    d = df[(df["method"] == method)].dropna(subset=["est_bpm", "ref_bpm"])
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 4.5))
    mean = (d["est_bpm"] + d["ref_bpm"]) / 2
    diff = d["est_bpm"] - d["ref_bpm"]
    acc = d["accepted"].astype(bool)
    ax.scatter(mean[acc], diff[acc], s=22, color=COLORS[method], label="accepted")
    ax.scatter(mean[~acc], diff[~acc], s=22, facecolors="none",
               edgecolors="grey", label="rejected by QC")
    if len(diff) > 1:
        bias, sd = diff.mean(), diff.std(ddof=1)
        for y, ls, txt in [(bias, "-", f"bias {bias:+.1f}"),
                           (bias + 1.96 * sd, "--", f"+1.96 SD {bias + 1.96 * sd:+.1f}"),
                           (bias - 1.96 * sd, "--", f"-1.96 SD {bias - 1.96 * sd:+.1f}")]:
            ax.axhline(y, color="black", ls=ls, lw=1)
            ax.annotate(txt, xy=(1, y), xycoords=("axes fraction", "data"),
                        xytext=(-4, 3), textcoords="offset points", ha="right", fontsize=8)
    ax.set_xlabel("Mean of estimate and reference (BPM)")
    ax.set_ylabel("Estimate − reference (BPM)")
    ax.set_title(f"Bland–Altman: {LABELS[method]} (n={len(d)}, QC off)")
    ax.legend(fontsize=8, loc="lower left")
    if own:
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=150)
        plt.close(fig)
    return ax


def error_by_method(summ: pd.DataFrame, path: str | None = None):
    s = summ[summ["subset"].isin(["all / no QC", "all / QC on"])]
    pivot = s.pivot(index="method", columns="subset", values="mae").reindex(
        [m for m in METHODS if m in set(s["method"])])
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(pivot))
    w = 0.38
    for i, (col, shade) in enumerate([("all / no QC", 0.45), ("all / QC on", 1.0)]):
        if col not in pivot:
            continue
        bars = ax.bar(x + (i - 0.5) * w, pivot[col], w,
                      color=[COLORS[m] for m in pivot.index], alpha=shade,
                      label=col.split(" / ")[1])
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_xticks(x, [LABELS[m] for m in pivot.index])
    ax.set_ylabel("Mean absolute error (BPM)")
    ax.set_title("Error by method, quality check off vs on")
    ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    plt.close(fig)


def error_by_condition(cond: pd.DataFrame, path: str | None = None):
    c = cond[~cond["condition"].str.startswith("ALL ")]
    if c.empty:
        return
    order = ["steady", "talking", "slow_translation", "fast_translation",
             "small_rotation", "medium_rotation"]
    conds = [o for o in order if o in set(c["condition"])]
    methods = [m for m in METHODS if m in set(c["method"])]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(conds))
    w = 0.8 / max(len(methods), 1)
    for i, m in enumerate(methods):
        vals = c[c["method"] == m].set_index("condition").reindex(conds)["mae"]
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, vals, w, color=COLORS[m], label=LABELS[m])
    ax.set_xticks(x, [k.replace("_", "\n") for k in conds], fontsize=8)
    ax.set_ylabel("Mean absolute error (BPM)")
    ax.set_title("Error by PURE recording condition (QC off)")
    ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    plt.close(fig)


def make_all(df: pd.DataFrame, summ: pd.DataFrame, cond: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    for m in METHODS:
        if (df["method"] == m).any():
            bland_altman(df, m, os.path.join(out_dir, f"bland_altman_{m}.png"))
    error_by_method(summ, os.path.join(out_dir, "error_by_method.png"))
    if not cond.empty:
        error_by_condition(cond, os.path.join(out_dir, "error_by_condition.png"))
