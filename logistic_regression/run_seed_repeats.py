"""Run a CLAM-matched 20-seed Monte Carlo study for logistic regression."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import yaml
from scipy import stats

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feature_extraction.scales import normalize_magnification, scale_tag


REPO_ROOT = Path("/workspaces/WSI-Classification")
SOURCE_CONFIG = REPO_ROOT / "logistic_regression" / "config.yml"
LEGACY_STUDY_DIR = (
    REPO_ROOT / "data" / "HE-MYO" / "Results" / "logistic_regression" / "seed_repeats_n20"
)
STUDY_DIR = LEGACY_STUDY_DIR
SEEDS = list(range(42, 62))
METRIC_KEYS = ("val_tissue", "val_slide", "test_tissue", "test_slide")
REQUIRED_EVALUATION_FILES = (
    "tissue_val_evaluation.json",
    "tissue_test_evaluation.json",
    "slide_val_evaluation.json",
    "slide_test_evaluation.json",
)


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp.

    Args:
        None: This helper takes no arguments.

    Returns:
        str: Timezone-aware UTC timestamp.
    """
    return datetime.now(timezone.utc).isoformat()


def seed_name(seed: int) -> str:
    """Return the isolated directory name for one seed.

    Args:
        seed (int): Nonnegative random seed.

    Returns:
        str: Zero-padded ``seed_XXX`` directory name.
    """
    return f"seed_{seed:03d}"


def seed_dir(seed: int) -> Path:
    """Return the isolated directory for one seed.

    Args:
        seed (int): Nonnegative random seed.

    Returns:
        Path: Absolute seed directory.
    """
    return STUDY_DIR / seed_name(seed)


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load one YAML mapping.

    Args:
        path (Path): YAML file path.

    Returns:
        Dict[str, Any]: Loaded mapping.
    """
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration '{path}' must contain a YAML mapping.")
    return loaded


def dump_yaml(path: Path, payload: Mapping[str, Any]) -> None:
    """Write one YAML mapping without sorting keys.

    Args:
        path (Path): Destination YAML path.
        payload (Mapping[str, Any]): Mapping to serialize.

    Returns:
        None: The file is written in place.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(payload), handle, sort_keys=False)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write one indented JSON document.

    Args:
        path (Path): Destination JSON path.
        payload (Mapping[str, Any]): JSON-serializable mapping.

    Returns:
        None: The file is written in place.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2)
        handle.write("\n")


def study_base_config(source: Mapping[str, Any]) -> Dict[str, Any]:
    """Build the comment-free study config used for every seed.

    Args:
        source (Mapping[str, Any]): Package YAML mapping.

    Returns:
        Dict[str, Any]: Study base configuration with isolated-path defaults.
    """
    config = deepcopy(dict(source))
    evaluation = dict(config.get("evaluation") or {})
    # Match the CLAM n=20 protocol: evaluate val/test at both bag levels only.
    evaluation["include_train"] = False
    evaluation["supplementary_bag_level"] = "slide"
    config["evaluation"] = evaluation
    config["paths"] = {
        "checkpoint": None,
        "evaluation_output": None,
        "attribution_output": None,
    }
    return config


def write_seed_config(base: Mapping[str, Any], seed: int) -> Path:
    """Write one seed-local YAML with isolated artifact paths.

    Args:
        base (Mapping[str, Any]): Study base configuration.
        seed (int): Repeat seed.

    Returns:
        Path: Written per-seed configuration path.
    """
    destination = seed_dir(seed)
    destination.mkdir(parents=True, exist_ok=True)
    config = deepcopy(dict(base))
    config["random_seed"] = int(seed)
    config["checkpoint_dir"] = str(destination)
    config["paths"] = {
        "checkpoint": str(destination / "best_model.joblib"),
        "evaluation_output": str(destination / "evaluation_results"),
        "attribution_output": str(destination / "attribution_heatmaps"),
    }
    config_path = destination / "config.yml"
    dump_yaml(config_path, config)
    return config_path


def initialize_study() -> Dict[str, Any]:
    """Create study-level source, base, and manifest files.

    Args:
        None: Paths are taken from module constants.

    Returns:
        Dict[str, Any]: Study base configuration mapping.
    """
    global STUDY_DIR
    source = load_yaml(SOURCE_CONFIG)
    target = normalize_magnification(source.get("magnification"))
    tag = f"_{scale_tag(target)}" if target is not None else ""
    STUDY_DIR = LEGACY_STUDY_DIR.with_name(f"{LEGACY_STUDY_DIR.name}{tag}")
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE_CONFIG, STUDY_DIR / "source_config.yml")
    base = study_base_config(source)
    dump_yaml(STUDY_DIR / "base_config.yml", base)
    manifest = {
        "created_utc": utc_now(),
        "n_repeats": len(SEEDS),
        "seeds": SEEDS,
        "base_seed": SEEDS[0],
        "source_config": str(SOURCE_CONFIG),
        "feature_model": source["feature_model"],
        "magnification": target,
        "bag_level": source["bag_level"],
        "selection_metric": source["selection_metric"],
        "pooling_statistics": list(source["pooling_statistics"]),
        "class_weight": source.get("class_weight"),
        "note": (
            "Each repeat changes only random_seed (data split + training RNG) "
            "and writes isolated checkpoint/evaluation paths."
        ),
    }
    write_json(STUDY_DIR / "study_manifest.json", manifest)
    if not (STUDY_DIR / "progress.json").is_file():
        write_json(STUDY_DIR / "progress.json", {"repeats": {}, "failures": {}})
    return base


def load_progress() -> Dict[str, Any]:
    """Load the incremental study progress document.

    Args:
        None: The progress path is a study-directory constant.

    Returns:
        Dict[str, Any]: Progress mapping with ``repeats`` and ``failures``.
    """
    path = STUDY_DIR / "progress.json"
    if not path.is_file():
        return {"repeats": {}, "failures": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.setdefault("repeats", {})
    payload.setdefault("failures", {})
    return payload


def seed_is_complete(seed: int) -> bool:
    """Return whether one seed has a checkpoint and required evaluations.

    Args:
        seed (int): Repeat seed.

    Returns:
        bool: ``True`` when train and val/test evaluations are present.
    """
    destination = seed_dir(seed)
    checkpoint = destination / "best_model.joblib"
    evaluation_dir = destination / "evaluation_results"
    if not checkpoint.is_file() or not evaluation_dir.is_dir():
        return False
    return all(
        (evaluation_dir / name).is_file() for name in REQUIRED_EVALUATION_FILES
    )


def extract_seed_metrics(seed: int) -> Dict[str, float]:
    """Read balanced accuracy and bag counts from one completed seed.

    Args:
        seed (int): Repeat seed.

    Returns:
        Dict[str, float]: CLAM-style progress metrics for one seed.
    """
    evaluation_dir = seed_dir(seed) / "evaluation_results"
    mapping = {
        "val_tissue": "tissue_val_evaluation.json",
        "val_slide": "slide_val_evaluation.json",
        "test_tissue": "tissue_test_evaluation.json",
        "test_slide": "slide_test_evaluation.json",
    }
    record: Dict[str, float] = {}
    for key, filename in mapping.items():
        payload = json.loads((evaluation_dir / filename).read_text(encoding="utf-8"))
        record[key] = float(payload["balanced_accuracy"])
        record[f"{key}_n_bags"] = float(payload["num_bags"])
    record["utc"] = utc_now()
    return record


def run_command(command: Sequence[str], log_path: Path) -> None:
    """Run one subprocess and tee its output to a log file.

    Args:
        command (Sequence[str]): Command and arguments.
        log_path (Path): Destination log path.

    Returns:
        None: The command completes successfully or raises.

    Raises:
        RuntimeError: If the subprocess exits with a nonzero status.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"$ {' '.join(command)}", flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.run(
            list(command),
            cwd=REPO_ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if process.returncode != 0:
        tail = log_path.read_text(encoding="utf-8")[-4000:]
        raise RuntimeError(
            f"Command failed ({process.returncode}): {' '.join(command)}\n{tail}"
        )


def run_seed(base: Mapping[str, Any], seed: int) -> Dict[str, float]:
    """Train and evaluate one isolated seed if it is not already complete.

    Args:
        base (Mapping[str, Any]): Study base configuration.
        seed (int): Repeat seed.

    Returns:
        Dict[str, float]: Extracted balanced-accuracy progress record.
    """
    config_path = write_seed_config(base, seed)
    destination = seed_dir(seed)
    if seed_is_complete(seed):
        print(f"Seed {seed} already complete; reusing artifacts.", flush=True)
        return extract_seed_metrics(seed)
    python = sys.executable
    run_command(
        [python, "-m", "logistic_regression.train", "--config", str(config_path)],
        destination / "train.log",
    )
    run_command(
        [python, "-m", "logistic_regression.evaluate", "--config", str(config_path)],
        destination / "evaluate.log",
    )
    if not seed_is_complete(seed):
        raise RuntimeError(f"Seed {seed} finished without required evaluation files.")
    return extract_seed_metrics(seed)


def summarize_values(values: Sequence[float]) -> Dict[str, float]:
    """Compute the CLAM n=20 descriptive statistics for one metric.

    Args:
        values (Sequence[float]): Completed per-seed metric values.

    Returns:
        Dict[str, float]: Mean, sample SD, SEM, t-interval, and order statistics.
    """
    array = np.asarray(values, dtype=np.float64)
    count = float(array.size)
    mean = float(array.mean())
    if array.size < 2:
        std = 0.0
        standard_error = 0.0
        t_critical = float("nan")
        half_width = 0.0
    else:
        std = float(array.std(ddof=1))
        standard_error = std / math.sqrt(array.size)
        t_critical = float(stats.t.ppf(0.975, array.size - 1))
        half_width = t_critical * standard_error
    q1 = float(np.quantile(array, 0.25, method="linear"))
    q3 = float(np.quantile(array, 0.75, method="linear"))
    return {
        "n": count,
        "mean": mean,
        "std": std,
        "standard_error": standard_error,
        "t_critical_95": t_critical,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
        "ci95_half_width": half_width,
        "min": float(array.min()),
        "q1": q1,
        "median": float(np.median(array)),
        "q3": q3,
        "max": float(array.max()),
        "iqr": q3 - q1,
        "range": float(array.max() - array.min()),
        "cv": std / mean if mean != 0.0 else float("nan"),
    }


def write_summaries(progress: Mapping[str, Any]) -> None:
    """Write the per-seed CSV and summary-statistics JSON from progress.

    Args:
        progress (Mapping[str, Any]): Incremental study progress.

    Returns:
        None: Summary artifacts are rewritten from completed repeats.
    """
    repeats = progress.get("repeats", {})
    completed = []
    for seed in SEEDS:
        record = repeats.get(str(seed))
        if record is None:
            continue
        completed.append(
            {
                "seed": int(seed),
                "val_tissue": float(record["val_tissue"]),
                "val_slide": float(record["val_slide"]),
                "test_tissue": float(record["test_tissue"]),
                "test_slide": float(record["test_slide"]),
            }
        )
    csv_path = STUDY_DIR / "per_seed_balanced_accuracy.csv"
    with csv_path.open("w", encoding="utf-8") as handle:
        handle.write("seed,val_tissue,val_slide,test_tissue,test_slide\n")
        for row in completed:
            handle.write(
                f"{row['seed']},"
                f"{row['val_tissue']:.10f},"
                f"{row['val_slide']:.10f},"
                f"{row['test_tissue']:.10f},"
                f"{row['test_slide']:.10f}\n"
            )
    summary = {
        "n_completed": len(completed),
        "seeds": [row["seed"] for row in completed],
        "per_seed": completed,
        "balanced_accuracy": {
            key: summarize_values([row[key] for row in completed])
            for key in METRIC_KEYS
        }
        if completed
        else {},
        "method": {
            "std": "sample standard deviation (ddof=1)",
            "standard_error": "SEM = s / sqrt(n)",
            "ci95": "Student t interval, two-sided 95%, df=n-1",
        },
    }
    write_json(STUDY_DIR / "summary_statistics.json", summary)


def main() -> None:
    """Initialize the study and run any unfinished seeds.

    Args:
        None: This entry point uses module-level study constants.

    Returns:
        None: Study artifacts are written under ``STUDY_DIR``.
    """
    base = initialize_study()
    progress = load_progress()
    write_summaries(progress)
    for seed in SEEDS:
        if str(seed) in progress["repeats"] and seed_is_complete(seed):
            print(f"Skipping completed seed {seed}.", flush=True)
            continue
        print(f"=== seed {seed} ===", flush=True)
        try:
            progress["repeats"][str(seed)] = run_seed(base, seed)
            progress["failures"].pop(str(seed), None)
        except Exception as error:
            progress["failures"][str(seed)] = {
                "error": str(error),
                "utc": utc_now(),
            }
            write_json(STUDY_DIR / "progress.json", progress)
            write_summaries(progress)
            raise
        write_json(STUDY_DIR / "progress.json", progress)
        write_summaries(progress)
        record = progress["repeats"][str(seed)]
        print(
            f"seed {seed}: "
            f"val_tissue={record['val_tissue']:.4f} "
            f"val_slide={record['val_slide']:.4f} "
            f"test_tissue={record['test_tissue']:.4f} "
            f"test_slide={record['test_slide']:.4f}",
            flush=True,
        )
    print(f"Completed {len(progress['repeats'])}/{len(SEEDS)} seeds.", flush=True)


if __name__ == "__main__":
    main()
