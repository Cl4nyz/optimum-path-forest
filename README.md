# Optimum-Path Forest experiments

This project runs the image classification and OPF benchmark experiments from a HyperPyYAML file. The command line entry point only loads the YAML and passes it to the experiment package. Data loading, model training, feature extraction, OPF methods, and experiment runners live in separate modules under `optimum_path_forest/`.

The two semi-supervised classifiers are project-owned overrides in `optimum_path_forest/opf_overrides/`. They subclass OPFython and OPForch classes at runtime; installing or editing either upstream repository is not required for the overrides.

## 1. Install system tools

Install Git and Miniforge (Conda). Use Python 3.12 for compatibility with the current OPForch project. Install a supported NVIDIA GPU driver if you plan to run cuOPF or OPFMST. The image model and OPForch can use CPU, but the cuOPF graph implementation requires CUDA-enabled RAPIDS libraries.

RAPIDS and PyTorch need compatible Python, CUDA, driver, and package versions. First create a Conda environment that includes `cudf` and `cugraph` using the [official RAPIDS install selector](https://docs.rapids.ai/install/). Use the selector's current command for your operating system and CUDA version. Its generated environment is the base environment for the following steps. For example, the RAPIDS documentation currently installs cuGraph through its `rapidsai` and `conda-forge` channels; follow the selector for compatible versions rather than mixing arbitrary CUDA package versions.

## 2. Clone the upstream libraries

Place the two upstream repositories beside this project. From the parent directory containing this project, run:

```bash
git clone https://github.com/gugarosa/opfython.git
git clone https://github.com/gugarosa/opforch.git
```

The example configuration expects the layout below. If you use another layout, update `repositories.opfython` and `repositories.opforch` in the YAML file.

```text
workspace/
├── opfython/
├── opforch/
└── optimum-path-forest/      # this project
```

The configuration files put these clone directories on Python's import path. Install their declared dependencies in the active environment with:

```bash
python -m pip install -e ../opfython -e ../opforch
```

Keep the cloned repositories on compatible revisions if you need to reproduce old results; upstream APIs can change.

## 3. Create the Python environment

Activate the RAPIDS environment you created, then from this project directory install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The runner also imports `mst_opf.OPFClassifier` from the OPForch checkout, as the original experiment did. Confirm that the cloned OPForch revision contains its `mst_opf.py` module at the repository root. The timing and MST experiment choices need that module.

## 4. Run an experiment

Choose one of the supplied configurations and run it from this directory:

```bash
python main.py configs/timing.yaml
```

Other ready-to-edit configurations are `configs/mst.yaml` and `configs/cuopf_power_sweep.yaml`. Set a distinct top-level `run_name` (for example `timing1` and `timing2`) to keep reports and experiment outputs from separate runs apart. Model checkpoints are shared across runs: the base model is keyed by dataset, and projected-model checkpoints are keyed by dataset and feature count. A rerun can therefore reuse compatible weights even when it has a different `run_name` or experiment type. Reports and result files remain under `runs/<run_name>/` and may be replaced when that same run name is reused. Change `datasets`, `modes`, `features`, prototype ratio, run counts, and experiment switches in the YAML. The timing config compares OPForch, cuOPF, and OPFMST; it needs a GPU with RAPIDS installed. The MST and power sweep configs select their respective runners.

Torchvision downloads built-in datasets (such as Flowers-102) into `datasets/` the first time they are requested. The `Cysts` and `Eggs` datasets are not downloaded automatically: place the source images in the expected split layout under `datasets/custom/intestinal-parasites-datasets/` before selecting them.

Reports and benchmark output are grouped under `runs/<run_name>/`. Checkpoints use the shared path configured by `paths.checkpoints` (default: `checkpoints/`), with projected checkpoints under `<dataset>/projections/<features>-features/`. Downloaded datasets remain shared under `datasets/`. Relative `paths.checkpoints` values resolve from the repository root. `run_name` defaults to `default`.

## Project layout

```text
main.py                          # HyperPyYAML entry point
configs/                         # experiment settings
optimum_path_forest/
├── orchestrator.py              # dispatches enabled runners
├── data.py                      # datasets and transforms
├── training.py                  # training and evaluation
├── models.py                    # ResNet and projection models
├── features.py                  # feature extraction and split preparation
├── algorithms.py                # OPF implementations and benchmark helpers
├── runners.py                   # MST, power sweep, and timing runners
└── opf_overrides/                # project-local OPFython / OPForch subclasses
```
