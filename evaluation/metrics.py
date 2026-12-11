"""Accuracy statistics (Person 2 / Team 2, task P2-3, features F10-F13).

Reads results/results.csv and writes:
    results/summary.csv        MAE, RMSE, r, Bland-Altman per method x subset   (F10, F12)
    results/by_condition.csv   MAE per PURE condition, still vs moving         (F11)
    results/repeatability.csv  run A vs run B, row by row                       (F13)
    results/*.png              charts (via evaluation/plots.py)

Usage (from facevitals/):
    python -m evaluation.metrics                       # latest real run
    python -m evaluation.metrics --run-id run1 --compare run2
    python -m evaluation.metrics --allow-placeholder   # test with fake data
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.loaders import STILL_CONDITIONS  # noqa: E402

RESULTS_DIR = os.path.join(ROOT, "results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "results.csv")
METHODS = ["green", "chrom", "pos"]
PLACEHOLDER_PREFIX = "PLACEHOLDER-"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_results(path: str = RESULTS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"run_id": str, "video_id": str, "reason": str})
    df["reason"] = df["reason"].fillna("")
    df["accepted"] = df["accepted"].astype(str).str.lower().isin(["true", "1"])
    df["est_bpm"] = pd.to_numeric(df["est_bpm"], errors="coerce")
    df["ref_bpm"] = pd.to_numeric(df["ref_bpm"], errors="coerce")
    df["error"] = df["est_bpm"] - df["ref_bpm"]
    df["abs_error"] = df["error"].abs()
    return df


def run_ids(df: pd.DataFrame, allow_placeholder: bool = False) -> list[str]:
    """Run ids in the order they first appear in the file."""
    ids = list(dict.fromkeys(df["run_id"]))
    if not allow_placeholder:
        ids = [r for r in ids if not r.startswith(PLACEHOLDER_PREFIX)]
    return ids


# --------------------------------------------------------------------------- #
# F10: accuracy statistics
# --------------------------------------------------------------------------- #

def accuracy(est, ref) -> dict:
    """MAE, RMSE, Pearson r and Bland-Altman agreement for paired values."""
    est = np.asarray(est, dtype=float)
    ref = np.asarray(ref, dtype=float)
    ok = np.isfinite(est) & np.isfinite(ref)
    est, ref = est[ok], ref[ok]
    n = int(est.size)
    if n == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "r": np.nan,
                "ba_bias": np.nan, "ba_lower": np.nan, "ba_upper": np.nan}
    diff = est - ref
    bias = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    r = (float(stats.pearsonr(est, ref)[0])
         if n > 2 and est.std() > 0 and ref.std() > 0 else np.nan)
    return {
        "n": n,
        "mae": float(np.abs(diff).mean()),
        "rmse": float(np.sqrt((diff ** 2).mean())),
        "r": r,
        "ba_bias": bias,
        "ba_lower": bias - 1.96 * sd,
        "ba_upper": bias + 1.96 * sd,
    }


def _subset_rows(df: pd.DataFrame, label: str, qc: bool) -> dict:
    """Stats for one method subset, with or without the quality check."""
    total = len(df)
    scored = df[df["accepted"]] if qc else df
    row = {"subset": f"{label} / {'QC on' if qc else 'no QC'}"}
    row.update(accuracy(scored["est_bpm"], scored["ref_bpm"]))
    row["rejection_rate"] = float(1 - df["accepted"].mean()) if (qc and total) else 0.0
    return row


# --------------------------------------------------------------------------- #
# F10 + F12: summary table, with and without the quality check
# --------------------------------------------------------------------------- #

def summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per method x subset (all data and per dataset, QC off and on)."""
    rows = []
    for method in METHODS:
        m = df[df["method"] == method]
        if m.empty:
            continue
        groups = [("all", m)] + [(name, g) for name, g in m.groupby("dataset")]
        for label, g in groups:
            for qc in (False, True):
                rows.append({"method": method, **_subset_rows(g, label, qc)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# F11: condition analysis (PURE only)
# --------------------------------------------------------------------------- #

def by_condition(df: pd.DataFrame, qc: bool = False) -> pd.DataFrame:
    """MAE per PURE condition and method, plus still-vs-moving groups."""
    pure = df[df["dataset"] == "PURE"]
    if qc:
        pure = pure[pure["accepted"]]
    if pure.empty:
        return pd.DataFrame(columns=["method", "condition", "group", "n", "mae", "rmse"])
    pure = pure.assign(group=np.where(pure["condition"].isin(STILL_CONDITIONS), "still", "moving"))
    rows = []
    for (method, cond), g in pure.groupby(["method", "condition"]):
        a = accuracy(g["est_bpm"], g["ref_bpm"])
        rows.append({"method": method, "condition": cond, "group": g["group"].iloc[0],
                     "n": a["n"], "mae": a["mae"], "rmse": a["rmse"]})
    for (method, grp), g in pure.groupby(["method", "group"]):
        a = accuracy(g["est_bpm"], g["ref_bpm"])
        rows.append({"method": method, "condition": f"ALL {grp}", "group": grp,
                     "n": a["n"], "mae": a["mae"], "rmse": a["rmse"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# F13: repeatability
# --------------------------------------------------------------------------- #

def repeatability(df: pd.DataFrame, run_a: str, run_b: str) -> tuple[pd.DataFrame, dict]:
    """Compare two runs row by row on (video_id, method)."""
    key = ["video_id", "method"]
    cols = key + ["est_bpm", "quality_score", "accepted"]
    a = df[df["run_id"] == run_a][cols]
    b = df[df["run_id"] == run_b][cols]
    merged = a.merge(b, on=key, how="outer", suffixes=("_a", "_b"), indicator=True)
    both = merged["_merge"] == "both"
    same_bpm = (merged["est_bpm_a"] == merged["est_bpm_b"]) | (
        merged["est_bpm_a"].isna() & merged["est_bpm_b"].isna())
    merged["identical"] = (both & same_bpm
                           & (merged["quality_score_a"] == merged["quality_score_b"])
                           & (merged["accepted_a"] == merged["accepted_b"]))
    merged["bpm_diff"] = (merged["est_bpm_a"] - merged["est_bpm_b"]).abs()
    merged = merged.drop(columns="_merge")
    info = {
        "run_a": run_a, "run_b": run_b,
        "rows_compared": int(both.sum()),
        "rows_missing": int((~both).sum()),
        "identical_rows": int(merged["identical"].sum()),
        "max_bpm_diff": float(merged["bpm_diff"].max()) if both.any() else np.nan,
    }
    info["fully_repeatable"] = info["rows_missing"] == 0 and info["identical_rows"] == info["rows_compared"]
    return merged, info


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=RESULTS_CSV)
    p.add_argument("--run-id", help="run to score (default: first real run)")
    p.add_argument("--compare", help="second run for the repeatability check (default: next run)")
    p.add_argument("--allow-placeholder", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)

    if not os.path.exists(args.results):
        sys.exit(f"{args.results} not found - run evaluation/run_eval.py first")
    df = load_results(args.results)
    ids = run_ids(df, args.allow_placeholder)
    if not ids:
        sys.exit("No real runs in results.csv (only placeholder runs). "
                 "Use --allow-placeholder to test with fake data.")
    run_id = args.run_id or ids[0]
    if run_id.startswith(PLACEHOLDER_PREFIX):
        print("WARNING: scoring a PLACEHOLDER run - these numbers are fake, do not report them.")
    cur = df[df["run_id"] == run_id]

    out = os.path.dirname(os.path.abspath(args.results))
    summ = summary(cur)
    summ.insert(0, "run_id", run_id)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    cond = by_condition(cur)
    cond.insert(0, "run_id", run_id)
    cond.to_csv(os.path.join(out, "by_condition.csv"), index=False)

    pd.set_option("display.width", 140)
    print(f"\n== Summary for run '{run_id}' ==")
    print(summ.round(2).to_string(index=False))
    if not cond.empty:
        print("\n== PURE condition analysis (no QC) ==")
        print(cond.round(2).to_string(index=False))

    other = args.compare or next((r for r in ids if r != run_id), None)
    if other:
        rep, info = repeatability(df, run_id, other)
        rep.to_csv(os.path.join(out, "repeatability.csv"), index=False)
        pd.Series(info).to_csv(os.path.join(out, "repeatability_summary.csv"), header=["value"])
        print("\n== Repeatability ==")
        for k, v in info.items():
            print(f"  {k}: {v}")
    else:
        print("\n(Only one run found - run run_eval.py again with a new --run-id for F13.)")

    if not args.no_plots:
        from evaluation import plots
        plots.make_all(cur, summ, cond, out)
        print(f"\nCharts saved in {out}")


if __name__ == "__main__":
    main()
