import time
import pandas as pd
import torch
import opfython.math.general as g
from sklearn.metrics import cohen_kappa_score
from . import runtime
from .training import set_seed
from .algorithms import (cuopf, _clear_gpu_state, _measure_gpu_callable, _flatten_labels, benchmark_opf_methods, OpforchSemiSupervisedOPF, MSTOPFClassifier)
from .features import prepare_feature_splits, prepare_features, save_results


def run_mst_experiment():
    def timed_call(callable_):
        start = time.perf_counter()
        result = callable_()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return result, elapsed_ms

    def flatten_labels(values):
        return torch.as_tensor(values).view(-1).cpu()

    def safe_ratio(numerator, denominator):
        if denominator == 0:
            return float("inf")
        return numerator / denominator

    records = []
    for mode in selected_modes:
        for ds_name in selected_datasets:
            for n_feat in n_features:
                print(f"{'=' * 10} MST-OPF | {mode} | {ds_name} | {n_feat} features {'=' * 10}")
                splits = prepare_feature_splits(mode, ds_name, n_feat)
                X_train = splits["X_train"]
                Y_train = splits["Y_train"]
                X_test = splits["X_test"]
                Y_test = splits["Y_test"]

                n_samples = Y_train.shape[0]
                prototype_indices = torch.randperm(n_samples)[:int(n_samples * prototype_ratio)].tolist()
                reference_opf = OpforchSemiSupervisedOPF(
                    distance="euclidean",
                    prototype_indices=prototype_indices,
                    pre_computed_distance=None,
                )
                _, reference_fit_ms = timed_call(lambda: reference_opf.fit(X_train, Y_train))
                reference_predictions, reference_predict_ms = timed_call(lambda: reference_opf.predict(X_test))

                mst_opf = MSTOPFClassifier(
                    k=10,
                    prototype_strategy="hard",
                    weighted=True,
                    verbose=False,
                    store_X=True,
                    prototype_indices=prototype_indices,
                )
                _, mst_fit_ms = timed_call(lambda: mst_opf.fit(X_train, Y_train))
                mst_predictions_gpu, mst_predict_ms = timed_call(lambda: mst_opf.predict(X_test))
                mst_predictions = mst_predictions_gpu.get()

                y_true = flatten_labels(Y_test)
                y_ref = flatten_labels(reference_predictions)
                y_mst = flatten_labels(mst_predictions)

                records.append({
                    "Mode": mode,
                    "Dataset": ds_name,
                    "Train_Samples": X_train.shape[0],
                    "Test_Samples": X_test.shape[0],
                    "Features": n_feat,
                    "Reference_Test_Acc": g.opf_accuracy(y_true, y_ref),
                    "MST_Test_Acc": g.opf_accuracy(y_true, y_mst),
                    "Reference_Test_Kappa": cohen_kappa_score(y_true.numpy(), y_ref.numpy()),
                    "MST_Test_Kappa": cohen_kappa_score(y_true.numpy(), y_mst.numpy()),
                    "Test_Match": (y_ref == y_mst).float().mean().item(),
                    "Reference_Fit_Time (ms)": int(reference_fit_ms),
                    "Reference_Predict_Time (ms)": int(reference_predict_ms),
                    "MST_Fit_Time (ms)": int(mst_fit_ms),
                    "MST_Predict_Time (ms)": int(mst_predict_ms),
                    "Fit_Speedup": round(safe_ratio(reference_fit_ms, mst_fit_ms), 4),
                    "Predict_Speedup": round(safe_ratio(reference_predict_ms, mst_predict_ms), 4),
                })
    save_results(records, REPORTS_PATH / "mst.csv")


def run_cuopf_power_sweep():
    result_path = REPORTS_PATH / "cuopf_power_sweep.csv"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    if result_path.exists() and not force_run:
        records = pd.read_csv(result_path).to_dict("records")

    for mode in selected_modes:
        for ds_name in selected_datasets:
            for n_feat in n_features:
                print(f"{'=' * 10} cuOPF power sweep | {mode} | {ds_name} | {n_feat} features {'=' * 10}")
                set_seed(SEED)
                already_done = any(
                    row.get("Mode") == mode
                    and row.get("Dataset") == ds_name
                    and int(row.get("Features", -1)) == int(n_feat)
                    for row in records
                )
                if already_done and not force_run:
                    print(f"Skipping existing results for {mode} | {ds_name} | {n_feat} features")
                    continue

                X_train, Y_train, report_path = prepare_features(mode, ds_name, n_feat)
                n_samples = Y_train.shape[0]
                prototype_indices = torch.randperm(n_samples)[:int(n_samples * prototype_ratio)].tolist()
                reference_opf = OpforchSemiSupervisedOPF(
                    distance="euclidean",
                    prototype_indices=prototype_indices,
                    pre_computed_distance=None,
                )
                reference_opf.fit(X_train, Y_train)
                # Compare cuOPF's fitted labels with the labels assigned by
                # the reference fit, not with predict(X_train), which treats
                # training samples as out-of-sample queries.
                reference_labels = reference_opf.subgraph.pred_labels.detach().cpu()

                sweep_records = []
                for power in powers:
                    print(f"Running cuOPF with power={power}...")
                    try:
                        predictions, _, _, _ = cuopf(
                            X_train, Y_train, prototype_indices, power=power
                        )
                        sweep_records.append({
                            "Method": "cuopf",
                            "Mode": mode,
                            "Dataset": ds_name,
                            "Features": n_feat,
                            "Power": power,
                            "OPF_Acc": g.opf_accuracy(Y_train, predictions),
                            "OPF_Kappa": cohen_kappa_score(Y_train, predictions),
                            "OPF_Match": (
                                torch.as_tensor(predictions).view(-1).cpu()
                                == reference_labels.view(-1)
                            ).float().mean().item(),
                        })
                    except ValueError as error:
                        print(f"Stopping power sweep: {error}")
                        break
                    except Exception as error:
                        print(f"cuOPF failed at power={power}: {error}")
                        break
                records.extend(sweep_records)
                save_results(records, result_path)


def run_timing_experiment():
    run_results = []
    timing_results = []
    datasets = (
        [name for name, config in DATASET_CONFIGS.items() if config["run"]]
        if TIMING_DATASETS is None
        else TIMING_DATASETS
    )

    for dataset in datasets:
        for n_features in TIMING_FEATURES:
            for seed in TIMING_SEEDS:
                print(f"{'=' * 10} Timing | {TIMING_MODE} | {dataset} | {n_features} features | seed {seed} {'=' * 10}")
                set_seed(seed)
                splits = prepare_feature_splits(TIMING_MODE, dataset, n_features)
                X_train, Y_train = splits["X_train"], splits["Y_train"]
                X_test, Y_test = splits["X_test"], splits["Y_test"]
                n_prototypes = max(1, int(len(Y_train) * prototype_ratio))
                generator = torch.Generator().manual_seed(seed)
                prototype_indices = torch.randperm(
                    len(Y_train), generator=generator
                )[:n_prototypes].tolist()
                runs, timings = benchmark_opf_methods(
                    X_train, Y_train, X_test, Y_test, prototype_indices,
                    dataset, n_features, len(Y_train), len(Y_test),
                    TIMING_RUNS, TIMING_WARMUPS, seed=seed,
                )
                run_results.append(runs)
                timing_results.append(timings)

    runs = pd.concat(run_results, ignore_index=True)
    timings = pd.concat(timing_results, ignore_index=True)
    runs.to_parquet(TIMING_RUNS_OUTPUT, index=False)
    timings.to_parquet(TIMING_TIMINGS_OUTPUT, index=False)
    print(f"Saved benchmark runs to {TIMING_RUNS_OUTPUT}")
    print(f"Saved benchmark timings to {TIMING_TIMINGS_OUTPUT}")

    if TIMING_SAVE_CSV:
        runs_csv = TIMING_RUNS_OUTPUT.with_suffix(".csv")
        timings_csv = TIMING_TIMINGS_OUTPUT.with_suffix(".csv")
        runs.to_csv(runs_csv, index=False)
        timings.to_csv(timings_csv, index=False)
        print(f"Saved benchmark runs CSV to {runs_csv}")
        print(f"Saved benchmark timings CSV to {timings_csv}")

    return runs, timings

