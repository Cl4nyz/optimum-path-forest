"""Dispatch configured experiment runners."""
from . import runtime


def run(config):
    runtime.configure(config)
    from .runners import run_cuopf_power_sweep, run_mst_experiment, run_timing_experiment

    experiments = config.get("experiments", {})
    enabled = []
    if experiments.get("mst", False):
        enabled.append(run_mst_experiment)
    if experiments.get("cuopf_power_sweep", False):
        enabled.append(run_cuopf_power_sweep)
    if experiments.get("timing", False):
        enabled.append(run_timing_experiment)
    if not enabled:
        raise ValueError("Enable at least one experiment in the YAML 'experiments' section.")

    seed = int(config.get("seed", 42))
    from .training import torch
    import numpy as np
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    for experiment in enabled:
        experiment()
