import gc, time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from . import runtime
from .training import set_seed
from .opf_overrides.opforch import CustomSemiSupervisedOPF as OpforchSemiSupervisedOPF
from mst_opf import OPFClassifier as MSTOPFClassifier


def cuopf(X, Y, prototype_indices, power=256, verbose=False):
    """Fit the power-weighted SSSP OPF and return labels and path costs."""
    import cudf, cugraph
    # Keep the normalized power weights in float64 to reduce underflow at
    # the large exponents used by the power sweep.
    X_local = X.detach().to(dtype=torch.float64).clone()
    dist_matrix = torch.cdist(X_local, X_local).triu(diagonal=1)
    src, dst = torch.where(dist_matrix > 0)
    weights = dist_matrix[src, dst]

    wmin = torch.min(weights, dim=0, keepdim=True)[0]
    wmax = torch.max(weights, dim=0, keepdim=True)[0]
    span = wmax - wmin
    if span.item() == 0:
        weights = torch.zeros_like(weights)
    else:
        weights = torch.pow((weights - wmin) / span, power)
    if torch.isinf(weights).any().item():
        raise ValueError("Infinite distance in cuOPF weights")

    n_samples = X.size(0)
    dummy_node = n_samples
    edges = cudf.DataFrame({"src": src, "dst": dst, "weight": weights})
    dummy_edges = cudf.DataFrame({
        "src": [dummy_node] * len(prototype_indices),
        "dst": prototype_indices,
        "weight": [0.0] * len(prototype_indices),
    })
    edges = cudf.concat([edges, dummy_edges], ignore_index=True)

    graph = cugraph.Graph(directed=False)
    graph.from_cudf_edgelist(edges, source="src", destination="dst", edge_attr="weight")
    shortest_paths = cugraph.sssp(graph, dummy_node)
    shortest_paths = shortest_paths.sort_values("vertex").reset_index(drop=True)
    shortest_paths = shortest_paths[shortest_paths["vertex"] != dummy_node]

    predecessors = shortest_paths["predecessor"].to_pandas().values.tolist()
    path_costs = shortest_paths["distance"].to_pandas().values.tolist()
    node_to_prototype = {int(p): int(p) for p in prototype_indices}
    labels = [0] * n_samples

    for node in range(n_samples):
        path = []
        current = node
        while current not in node_to_prototype:
            path.append(current)
            current = int(predecessors[current])
        prototype = node_to_prototype[current]
        for path_node in path:
            node_to_prototype[path_node] = prototype
        labels[node] = int(Y[prototype])

    if verbose:
        print(f"cuOPF power={power}: assigned {len(labels)} labels")
    return labels, path_costs, float(wmin.item()), float(wmax.item())


def cuopf_predict(X, X_train, train_labels, train_costs, wmin, wmax, power=256):
    """Predict by the lowest accumulated SSSP cost plus query-edge weight."""
    X_query = X.detach().to(dtype=torch.float64)
    X_reference = X_train.detach().to(device=X_query.device, dtype=torch.float64)
    distances = torch.cdist(X_query, X_reference)
    span = wmax - wmin
    if span == 0:
        edge_costs = torch.zeros_like(distances)
    else:
        edge_costs = ((distances - wmin) / span).clamp_(0, 1).pow_(power)
    train_costs = torch.as_tensor(train_costs, device=edge_costs.device,
                                   dtype=torch.float64).view(1, -1)
    total_costs = edge_costs + train_costs
    indices = torch.argmin(total_costs, dim=1)
    labels = torch.as_tensor(train_labels, device=indices.device)
    return labels[indices]


def synchronize_devices():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    try:
        import cupy as cp
        cp.cuda.Stream.null.synchronize()
    except Exception:
        pass


def _flatten_labels(values):
    return torch.as_tensor(values).view(-1).cpu()


def _clear_gpu_state():
    synchronize_devices()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def _measure_gpu_callable(callable_):
    """Measure a callable with CUDA events, falling back to a CPU clock."""
    if torch.cuda.is_available():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = callable_()
        synchronize_devices()
        end.record()
        end.synchronize()
        elapsed_ms = float(start.elapsed_time(end))
        vram_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        start = time.perf_counter()
        result = callable_()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        vram_peak_mb = 0.0
    synchronize_devices()
    return result, elapsed_ms, vram_peak_mb


def benchmark_opf_methods(
    X_train,
    Y_train,
    X_test,
    Y_test,
    prototype_indices,
    dataset,
    n_features,
    train_size,
    test_size,
    runs,
    warmups,
    cuopf_power=256,
    seed=42,
):
    run_records = []
    timing_records = []
    reference_train = reference_test = None
    prototype_features = X_train[prototype_indices]
    prototype_labels = Y_train[torch.as_tensor(prototype_indices, device=Y_train.device)]

    def run_algorithm(algorithm, build_model=None):
        nonlocal reference_train, reference_test
        for run_idx in range(warmups + runs):
            _clear_gpu_state()
            set_seed(seed)
            model = build_model() if build_model is not None else None

            if algorithm == "cuopf":
                fit_fn = lambda: cuopf(
                    X_train, Y_train, prototype_indices, power=cuopf_power, verbose=False
                )
                predict_fn = lambda: cuopf_predict(
                    X_test, X_train, cuopf_fit[0], cuopf_fit[1],
                    cuopf_fit[2], cuopf_fit[3], power=cuopf_power
                )
            else:
                fit_fn = lambda: model.fit(X_train, Y_train)
                predict_fn = lambda: model.predict(X_test)

            fit_result, fit_ms, fit_vram = _measure_gpu_callable(fit_fn)
            if algorithm == "cuopf":
                cuopf_fit = fit_result

            _clear_gpu_state()
            test_predictions, predict_ms, predict_vram = _measure_gpu_callable(predict_fn)
            if algorithm == "cuopf":
                train_predictions = torch.as_tensor(cuopf_fit[0])
            elif algorithm == "opfmst":
                # fit has already assigned each training node to its winning
                # prototype; predict(X_train) would treat them as queries.
                train_predictions = model.train_labels_
            else:
                # The reference implementation stores the fitted labels in
                # its subgraph. Its predict(X_train) is also an out-of-sample
                # query and is not the fit result.
                train_predictions = model.subgraph.pred_labels

            train_predictions = _flatten_labels(train_predictions)
            test_predictions = _flatten_labels(
                test_predictions.get() if hasattr(test_predictions, "get") else test_predictions
            )

            if algorithm == "reference" and run_idx == warmups:
                reference_train = train_predictions
                reference_test = test_predictions

            if run_idx >= warmups:
                train_match = float((reference_train == train_predictions).float().mean())
                test_match = float((reference_test == test_predictions).float().mean())
                common = {
                    "dataset": dataset,
                    "n_samples": train_size,
                    "n_features": n_features,
                    "algorithm": algorithm,
                    "seed": seed,
                    "run": run_idx - warmups,
                }
                run_records.append({
                    **common,
                    "match_score_train": train_match,
                    "match_score_test": test_match,
                })
                timing_records.extend([
                    {
                        **common,
                        "phase": "fit",
                        "time_ms": fit_ms,
                        "vram_peak_mb": fit_vram,
                    },
                    {
                        **common,
                        "phase": "predict",
                        "time_ms": predict_ms,
                        "vram_peak_mb": predict_vram,
                    },
                ])

    run_algorithm("reference", lambda: OpforchSemiSupervisedOPF(
        distance="euclidean",
        prototype_indices=prototype_indices,
        pre_computed_distance=None,
    ))
    run_algorithm("cuopf")
    run_algorithm("opfmst", lambda: MSTOPFClassifier(
        k=10,
        prototype_strategy="hard",
        weighted=True,
        verbose=False,
        store_X=True,
        prototype_indices=prototype_indices,
    ))
    return pd.DataFrame(run_records), pd.DataFrame(timing_records)

