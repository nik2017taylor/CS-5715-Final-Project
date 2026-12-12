"""Wall-clock timing of every stage and model fit, run information, and the cost report."""

import hashlib
import os
import platform
import sys
import time
from contextlib import contextmanager
from importlib import metadata

import numpy as np
import pandas as pd

from experiment_compat import HAVE_SCIPY, HAVE_SKLEARN, sklearn, sklearn_in_use
from experiment_config import ExperimentSettings, log
from experiment_data import price_cache_path
from torch_runtime import DEVICE, HAVE_TORCH, torch


class CostTracker:
    """Collects stage timings and one cost row per feature set and learner."""

    def __init__(self):
        self.stages = []          # dicts: stage, seconds
        self.cost_rows = []       # dicts: model, learner, test_days, and the learner's cost

    @contextmanager
    def stage(self, name: str):
        """``with tracker.stage("name"):`` records the wall-clock time of the block."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.stages.append(dict(stage=name, seconds=round(time.perf_counter() - t0, 3)))

    def add_cost(self, model_id: int, learner: str, test_days: int, cost: dict) -> None:
        self.cost_rows.append(dict(model=model_id, learner=learner, test_days=test_days, **cost))


def peak_memory_mb():
    """Peak resident memory of this Python process in MB, if the platform reports it."""
    try:
        import resource                                  # Linux / macOS
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 1024 if sys.platform != "darwin" else peak / 1024 ** 2
    except Exception:                                    # noqa: BLE001
        pass
    try:
        import psutil                                    # Windows, if psutil is installed
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 1024 ** 2
    except Exception:                                    # noqa: BLE001
        return None


def package_version(name: str) -> str:
    """Installed version of a distribution, or 'not installed'."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def file_sha256(path: str) -> str:
    """SHA-256 checksum of a file, to tell whether two runs used the same price snapshot."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def price_data_source(settings: ExperimentSettings) -> tuple[str, str]:
    """The price file used and its checksum ('synthetic' for generated prices)."""
    if settings.use_synthetic_data:
        return "synthetic random walk", "n/a"
    path = settings.local_csv or price_cache_path(settings)
    return (path, file_sha256(path)) if os.path.exists(path) else (path, "file not found")


def write_run_info(settings: ExperimentSettings) -> dict:
    """Writes run_info.txt: hardware, exact library versions, price data checksum and run settings."""
    use_sk = sklearn_in_use(settings.use_sklearn)
    info = {"Python": sys.version.split()[0], "Platform": platform.platform(),
            "Processor": platform.processor() or platform.machine(), "Logical CPUs": os.cpu_count(),
            "NumPy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": (sklearn.__version__ + (" (used)" if use_sk else " (not used)")) if HAVE_SKLEARN
            else "not installed (built-in NumPy versions used)",
            "SciPy": package_version("scipy") if HAVE_SCIPY else "not installed (built-in versions used)",
            "Matplotlib": package_version("matplotlib"),
            "yfinance": package_version("yfinance"),
            "PyTorch": torch.__version__ if HAVE_TORCH else "not installed",
            "Device": (str(DEVICE) + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
            if HAVE_TORCH else "n/a",
            "PyTorch CPU threads": torch.get_num_threads() if HAVE_TORCH else "n/a",
            "Run mode": f"{settings.run_mode} {settings.preset}", "Feature sets": settings.feature_sets}
    info["Price data"], info["Price data SHA-256"] = price_data_source(settings)
    with open(os.path.join(settings.output_dir, "run_info.txt"), "w", encoding="utf-8") as f:
        for k, v in info.items():
            f.write(f"{k}: {v}\n")
    return info


def report_cost(tracker: CostTracker, total_seconds: float, output_dir: str):
    """Writes stage_timings.csv and computational_cost.csv and prints the cost summary.

    Returns:
        The cost table, or None when no model was fitted.
    """
    peak = peak_memory_mb()
    tracker.stages.append(dict(stage="Total run", seconds=round(total_seconds, 3)))
    stages = pd.DataFrame(tracker.stages)
    stages.to_csv(os.path.join(output_dir, "stage_timings.csv"), index=False)
    if not tracker.cost_rows:
        return None
    cost = pd.DataFrame(tracker.cost_rows)
    cost["inference_ms_per_test_day"] = 1000 * cost["inference_seconds"] / cost["test_days"]
    cost.to_csv(os.path.join(output_dir, "computational_cost.csv"), index=False)

    log("\n" + "=" * 110)
    log("COMPUTATIONAL COST (seconds of wall-clock time on this machine)")
    log("=" * 110)
    show = cost[["model", "learner", "parameters", "tuning_fits", "tuning_seconds", "final_epochs",
                 "final_train_seconds_per_seed", "seconds_per_epoch", "train_samples_per_second",
                 "inference_seconds", "total_seconds"]].copy()
    log(show.rename(columns={"tuning_fits": "fits", "final_epochs": "epochs",
                             "final_train_seconds_per_seed": "train_s/seed", "seconds_per_epoch": "s/epoch",
                             "train_samples_per_second": "samples/s", "inference_seconds": "predict_s",
                             "tuning_seconds": "tuning_s", "total_seconds": "total_s"}).round(3).to_string(index=False))
    tot = cost.groupby("learner")[["tuning_seconds", "total_seconds"]].sum()
    log("\nTotals by model (all feature sets):")
    for learner, r in tot.iterrows():
        log(f"  {learner:<12} tuning {r.tuning_seconds:8.1f} s   total {r.total_seconds:8.1f} s "
            f"({100 * r.total_seconds / total_seconds:4.1f}% of the run)")
    log("\nStages:")
    for _, r in stages.iterrows():
        log(f"  {r.stage:<45} {r.seconds:9.1f} s")
    if peak:
        log(f"\nPeak memory of this Python process: about {peak:,.0f} MB")
    return cost
