"""Check that two result folders hold the same results.

Compares every result CSV that both runs write. Wall-clock timings differ between any
two runs, so timing columns and files are left out; everything else must match.

Usage::

    python tools/compare_runs.py results_v2 results_modular          # exact match
    python tools/compare_runs.py results_v2 results_modular --rtol 1e-9
    python tools/compare_runs.py results_v2 results_modular --learners LSTM Transformer

``--learners`` compares only those learners (and the buy-and-hold and trend-rule
benchmarks). Use it to check that the method fixes, which change the baseline and add
the matched-input Transformer, left the LSTM's and Transformer's results unchanged.

Exit code 0 when the folders match, 1 otherwise.
"""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

RESULT_FILES = [
    "results_table.csv", "seed_results.csv", "test_predictions.csv", "test_predictions_by_seed.csv",
    "chosen_hyperparameters.csv", "calibration.csv", "backtest_metrics.csv", "backtest_seeds.csv",
    "backtest_differences.csv", "random_signal_test.csv", "computational_cost.csv",
]
ALL_LEARNERS = ["Baseline", "LSTM", "Transformer", "Transformer-matched"]
BENCHMARKS = {"Buy & hold", "Trend rule"}
# Columns of computational_cost.csv that do not depend on wall-clock time.
COST_KEEP = ["model", "learner", "test_days", "parameters", "tuning_fits", "tuning_epochs", "final_seeds",
             "final_epochs"]


def load(folder: str, name: str):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:          # e.g. no backtest differences in a baseline-only run
        return pd.DataFrame()
    if name == "computational_cost.csv":
        df = df[[c for c in COST_KEEP if c in df.columns]]
    return df


def keep_learners(df: pd.DataFrame, learners) -> pd.DataFrame:
    """Rows and columns of ``df`` that belong to ``learners`` or to the benchmarks."""
    if learners is None or len(df.columns) == 0:
        return df
    keep = set(learners) | BENCHMARKS
    dropped = [m for m in ALL_LEARNERS if m not in keep]
    if "learner" in df.columns:
        df = df[df["learner"].isin(keep)]
    if "comparison" in df.columns:
        df = df[df["comparison"].map(lambda c: all(side.strip() in keep for side in c.split(" - ")))]
    pattern = re.compile(r"^(?:model\d+_)?(" + "|".join(map(re.escape, dropped)) + r")(?:_|$)") if dropped else None
    if pattern is not None:
        df = df[[c for c in df.columns if not pattern.match(c)]]
    return df.reset_index(drop=True)


def compare_frames(a: pd.DataFrame, b: pd.DataFrame, rtol: float, atol: float) -> list[str]:
    """Differences between two tables: shape, columns, text cells and numbers."""
    problems = []
    if len(a) == 0 and len(b) == 0:
        return problems                       # both empty (e.g. no comparisons in a baseline-only run)
    if list(a.columns) != list(b.columns):
        return [f"columns differ: {list(a.columns)} vs {list(b.columns)}"]
    if a.shape != b.shape:
        return [f"shape differs: {a.shape} vs {b.shape}"]
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            same = np.isclose(xv, yv, rtol=rtol, atol=atol, equal_nan=True)
            if not same.all():
                i = int(np.argmin(same))
                problems.append(f"column {col!r}: {int((~same).sum())} value(s) differ, first at row {i}: "
                                f"{xv[i]!r} vs {yv[i]!r} (max abs diff {np.nanmax(np.abs(xv - yv)):.3g})")
        elif not x.astype(str).equals(y.astype(str)):
            i = int(np.argmax(x.astype(str).to_numpy() != y.astype(str).to_numpy()))
            problems.append(f"column {col!r}: text differs, first at row {i}: {x.iloc[i]!r} vs {y.iloc[i]!r}")
    return problems


def compare_folders(reference: str, candidate: str, rtol: float = 0.0, atol: float = 0.0, learners=None,
                    ignore_columns=(), skip_files=()) -> dict:
    """Compares the result CSVs of two folders (only ``learners`` and the benchmarks, if given).

    ``ignore_columns`` and ``skip_files`` leave out columns and files from the comparison.

    Returns:
        ``{file name: list of problems}`` for every result file found in either folder;
        an empty list means the file matches.
    """
    report = {}
    for name in RESULT_FILES:
        if name in skip_files:
            continue
        a, b = load(reference, name), load(candidate, name)
        if a is None and b is None:
            continue
        if a is None or b is None:
            report[name] = [f"only in {'candidate' if a is None else 'reference'}"]
            continue
        a, b = keep_learners(a, learners), keep_learners(b, learners)
        a = a[[c for c in a.columns if c not in ignore_columns]]
        b = b[[c for c in b.columns if c not in ignore_columns]]
        report[name] = compare_frames(a, b, rtol, atol)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", help="folder from the legacy script, e.g. results_v2")
    parser.add_argument("candidate", help="folder from run_experiment.py, e.g. results_modular")
    parser.add_argument("--rtol", type=float, default=0.0, help="relative tolerance (default: exact)")
    parser.add_argument("--atol", type=float, default=0.0, help="absolute tolerance (default: exact)")
    parser.add_argument("--learners", nargs="+", choices=ALL_LEARNERS,
                        help="compare only these learners (and the benchmarks)")
    args = parser.parse_args(argv)
    report = compare_folders(args.reference, args.candidate, args.rtol, args.atol, args.learners)
    if not report:
        print("No result files found.")
        return 1
    ok = True
    for name, problems in report.items():
        if problems:
            ok = False
            print(f"DIFFERENT  {name}")
            for p in problems:
                print(f"           {p}")
        else:
            print(f"same       {name}")
    print("\nAll result files match." if ok else "\nThe runs differ (see above).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
