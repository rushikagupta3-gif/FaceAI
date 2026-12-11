"""Evaluation runner (Person 2 / Team 2, task P2-2, feature F9).

Calls estimate_bpm() on every dataset video for every method and appends one row
per (video, method) to results/results.csv.

Usage (from the facevitals/ folder):

    python -m evaluation.run_eval --run-id run1            # real pipeline
    python -m evaluation.run_eval --run-id run2            # second run, for F13
    python -m evaluation.run_eval --placeholder --limit 5  # before Person 1's code lands

Options: --dataset ubfc|pure|all, --methods green chrom pos, --limit N, --overwrite.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.loaders import load_pure, load_ubfc  # noqa: E402

RESULTS_DIR = os.path.join(ROOT, "results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "results.csv")
METHODS = ["green", "chrom", "pos"]
COLUMNS = ["run_id", "video_id", "dataset", "condition", "method",
           "est_bpm", "ref_bpm", "quality_score", "accepted", "reason"]
PLACEHOLDER_PREFIX = "PLACEHOLDER-"


def get_estimator(use_placeholder: bool):
    """Return Person 1's estimate_bpm, or the placeholder."""
    if use_placeholder:
        from evaluation.placeholder import estimate_bpm
        return estimate_bpm
    try:
        from pipeline.estimate import estimate_bpm
    except ImportError as exc:
        sys.exit(f"pipeline.estimate.estimate_bpm is not available yet ({exc}).\n"
                 "Run with --placeholder until Person 1 merges it.")
    return estimate_bpm


def load_records(dataset: str) -> list[dict]:
    if dataset == "ubfc":
        return load_ubfc()
    if dataset == "pure":
        return load_pure()
    return load_ubfc() + load_pure()


def _drop_run(path: str, run_id: str) -> None:
    """Remove existing rows of one run so it can be re-run cleanly."""
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["run_id"] != run_id]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def _existing_run_ids(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {r["run_id"] for r in csv.DictReader(f)}


def run(run_id: str, records: list[dict], methods: list[str], estimate_bpm,
        out_path: str = RESULTS_CSV, overwrite: bool = False) -> int:
    """Evaluate every record × method; returns the number of rows written."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if run_id in _existing_run_ids(out_path):
        if not overwrite:
            sys.exit(f"run_id '{run_id}' already exists in {out_path}; "
                     "pick a new id or pass --overwrite")
        _drop_run(out_path, run_id)

    new_file = not os.path.exists(out_path)
    written = 0
    total = len(records) * len(methods)
    start = time.time()
    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        for rec in records:
            for method in methods:
                row = {"run_id": run_id, "video_id": rec["video_id"],
                       "dataset": rec["dataset"], "condition": rec["condition"],
                       "method": method, "ref_bpm": rec["ref_bpm"]}
                try:
                    res = estimate_bpm(rec["video_path"], method)
                    row.update(est_bpm=round(float(res["bpm"]), 2),
                               quality_score=round(float(res["quality_score"]), 3),
                               accepted=bool(res["accepted"]),
                               reason=res.get("reason") or "")
                except Exception as exc:  # keep going; one bad video must not kill the run
                    row.update(est_bpm="", quality_score=0.0, accepted=False,
                               reason=f"error: {type(exc).__name__}: {exc}")
                writer.writerow(row)
                f.flush()
                written += 1
                print(f"[{written}/{total}] {rec['video_id']:<18} {method:<6} "
                      f"est={row['est_bpm']!s:<7} ref={rec['ref_bpm']:<7} "
                      f"accepted={row['accepted']}")
    print(f"Done: {written} rows for run '{run_id}' in {time.time() - start:.1f}s -> {out_path}")
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", default="run1")
    p.add_argument("--dataset", choices=["ubfc", "pure", "all"], default="all")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--limit", type=int, default=None, help="only the first N videos")
    p.add_argument("--placeholder", action="store_true", help="use the fake estimate_bpm()")
    p.add_argument("--overwrite", action="store_true", help="replace an existing run_id")
    p.add_argument("--out", default=RESULTS_CSV)
    args = p.parse_args(argv)

    records = load_records(args.dataset)
    if args.limit:
        records = records[: args.limit]
    if not records:
        sys.exit("No dataset videos found. Put UBFC-rPPG / PURE under data/raw/ "
                 "(see docs/data_dictionary.md).")

    run_id = args.run_id
    if args.placeholder and not run_id.startswith(PLACEHOLDER_PREFIX):
        run_id = PLACEHOLDER_PREFIX + run_id
    run(run_id, records, args.methods, get_estimator(args.placeholder),
        out_path=args.out, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
