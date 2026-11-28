#!/usr/bin/env python3
"""Load experiment settings and hand them to the experiment package."""
import argparse
from pathlib import Path
from hyperpyyaml import load_hyperpyyaml

from optimum_path_forest.orchestrator import run


def main():
    parser = argparse.ArgumentParser(description="Run configured OPF experiments")
    parser.add_argument("config", type=Path, help="HyperPyYAML experiment configuration")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as stream:
        config = load_hyperpyyaml(stream)
    run(config)


if __name__ == "__main__":
    main()
