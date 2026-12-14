"""Runtime configuration shared by the experiment modules."""
from pathlib import Path
import importlib
import sys
import torch

_CONFIG = {}
ROOT = Path(__file__).resolve().parents[1]


def config():
    return _CONFIG


def configure(values):
    """Apply one HyperPyYAML mapping before dispatching experiment runners."""
    global _CONFIG
    _CONFIG = dict(values)
    paths = _CONFIG.get("paths", {})
    repositories = _CONFIG.get("repositories", {})
    for repository in ("opfython", "opforch"):
        repo_path = repositories.get(repository)
        if repo_path:
            resolved_repo = _resolve(repo_path)
            if not resolved_repo.exists():
                raise FileNotFoundError(f"Configured {repository} checkout was not found: {resolved_repo}")
            sys.path.insert(0, str(resolved_repo))
    run_name = str(_CONFIG.get("run_name", "default"))
    run_root = _resolve(paths.get("runs", "runs")) / run_name
    checkpoint_root = _resolve(paths.get("checkpoints", "checkpoints"))
    common = {
        "CHECKPOINTS_PATH": checkpoint_root,
        "REPORTS_PATH": run_root / paths.get("reports", "reports"),
        "OUTPUT_PATH": run_root / paths.get("output", "output"),
        "DOWNLOAD_PATH": _resolve(paths.get("datasets", "datasets")),
        "DATA_ROOT": _resolve(paths.get("custom_datasets", "datasets/custom")),
        "BATCH_SIZE": int(_CONFIG.get("batch_size", 64)),
        "SEED": int(_CONFIG.get("seed", 42)),
        "N_WORKERS": int(_CONFIG.get("num_workers", 4)),
        "device": _CONFIG.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"),
    }
    for path in common.values():
        if isinstance(path, Path):
            path.mkdir(parents=True, exist_ok=True)

    data = importlib.import_module(".data", __package__)
    data.configure_data(common)
    dataset_names = _CONFIG.get("datasets", ["Flowers-102"])
    dataset_configs = {
        name: {"loader": data.DATASET_LOADERS[name], "run": True}
        for name in dataset_names
    }
    mode_names = _CONFIG.get("modes", ["finetune", "no-finetune", "random-init"])
    features = _CONFIG.get("features", [256, 512, 1024])
    powers = _CONFIG.get("powers", [2**p for p in range(13)])
    selected = {
        **common,
        "DATASET_CONFIGS": dataset_configs,
        "selected_modes": mode_names,
        "selected_datasets": dataset_names,
        "n_features": features,
        "modes": mode_names,
        "powers": powers,
        "prototype_ratio": float(_CONFIG.get("prototype_ratio", 0.5)),
        "force_run": bool(_CONFIG.get("force_run", False)),
        "TIMING_RUNS": int(_CONFIG.get("timing", {}).get("runs", 1)),
        "TIMING_WARMUPS": int(_CONFIG.get("timing", {}).get("warmups", 2)),
        "TIMING_MODE": _CONFIG.get("timing", {}).get("mode", "finetune"),
        "TIMING_DATASETS": _CONFIG.get("timing", {}).get("datasets"),
        "TIMING_FEATURES": _CONFIG.get("timing", {}).get("features", [32, 64, 128]),
        "TIMING_SEEDS": _CONFIG.get("timing", {}).get("seeds", [42, 43]),
        "TIMING_SAVE_CSV": bool(_CONFIG.get("timing", {}).get("save_csv", True)),
        "TIMING_RUNS_OUTPUT": _run_output(_CONFIG.get("timing", {}).get("runs_output", "opf_benchmark_runs.parquet"), common["OUTPUT_PATH"]),
        "TIMING_TIMINGS_OUTPUT": _run_output(_CONFIG.get("timing", {}).get("timings_output", "opf_benchmark_timings.parquet"), common["OUTPUT_PATH"]),
        "RUN_MST_EXPERIMENT": bool(_CONFIG.get("experiments", {}).get("mst", False)),
        "RUN_CUOPF_POWER_SWEEP": bool(_CONFIG.get("experiments", {}).get("cuopf_power_sweep", False)),
        "RUN_TIMING_EXPERIMENT": bool(_CONFIG.get("experiments", {}).get("timing", True)),
        "SANITY_RUN": bool(_CONFIG.get("sanity", {}).get("enabled", False)),
        "SANITY_SAMPLES_PER_SPLIT": int(_CONFIG.get("sanity", {}).get("samples_per_split", 200)),
    }
    module_names = ("training", "data", "models", "features", "algorithms", "runners")
    for name in module_names:
        module = importlib.import_module(f".{name}", __package__)
        for key, value in selected.items():
            setattr(module, key, value)


def _run_output(value, output_root):
    path = Path(value).expanduser()
    return path if path.is_absolute() else output_root / path.name


def _resolve(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path
