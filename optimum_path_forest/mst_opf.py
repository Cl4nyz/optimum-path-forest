import argparse
from collections import deque
import time
from typing import List, Optional, Tuple, Union
import warnings

import cudf
import cugraph
import cupy as cp
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
import torch

from opforch.models import CustomSemiSupervisedOPF
import opforch.math.general as g

DEVICE = "cpu"

class OPFClassifier:
    def __init__(
        self,
        k: int = 10,
        prototype_strategy: str = 'density',
        weighted: bool = True,
        verbose: bool = False,
        prototype_indices: Optional[List[int]] = None,
        store_X: bool = True
    ):
        self.k = k
        self.prototype_strategy = prototype_strategy
        self.weighted = weighted
        self.verbose = verbose
        self.store_X = store_X
        self.prototype_indices = prototype_indices

        self.X_train_ = None
        self.y_train_ = None
        self.prototypes_ = None
        self.prototype_labels_ = None
        self.train_labels_ = None
        self.train_costs_ = None
        self.mst_edges_ = None
        self.mst_graph_ = None
        self.n_features_in_ = None
        self.classes_ = None
        self.n_samples_in_ = None

    @staticmethod
    def _to_cupy(array: Union[np.ndarray, cp.ndarray, torch.Tensor]) -> cp.ndarray:
        if isinstance(array, cp.ndarray):
            return array
        if isinstance(array, torch.Tensor):
            array = array.detach()
            if array.is_cuda:
                return cp.from_dlpack(array)
            array = array.numpy()
        return cp.asarray(array)

    def fit(self, X: Union[np.ndarray, cp.ndarray, torch.Tensor], y: Union[np.ndarray, cp.ndarray, torch.Tensor]):
        start_time = time.time()

        X = self._to_cupy(X)
        y = self._to_cupy(y)

        self.n_samples_in_ = X.shape[0]
        self.n_features_in_ = X.shape[1]

        if self.store_X:
            self.X_train_ = X
            self.y_train_ = y

        self.classes_ = cp.unique(y).get()

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"OPF Training: {X.shape[0]} samples, {X.shape[1]} features")
            print(f"Classes: {self.classes_}")
            print(f"{'='*60}\n")
            print("Step 1/4: Building KNN graph...")
            
        knn_graph = self._build_complete_graph(X)

        if self.verbose:
            print("\nStep 2/4: Computing Minimum Spanning Tree...")

        mst = self._compute_mst(knn_graph)
        
        self.mst_edges_ = mst
        self.mst_graph_ = self._edges_to_graph(mst)

        if self.verbose:
            print("\nStep 3/4: Selecting prototypes...")

        prototypes = self._select_prototypes(X, y, mst)
        self.prototypes_ = prototypes
        self.prototype_labels_ = y[prototypes]

        if self.verbose:
            print("\nStep 4/4: Propagating labels across MST...")

        self.train_labels_ = self._propagate_labels(mst, prototypes, y)

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Training complete! Total time: {time.time() - start_time:.2f}s")
            print(f"{'='*60}\n")

        return self

    def predict(self, X: Union[np.ndarray, cp.ndarray, torch.Tensor]) -> cp.ndarray:
        if self.train_labels_ is None or self.train_costs_ is None or self.X_train_ is None:
            raise RuntimeError("Model must be fitted with store_X=True.")

        X = self._to_cupy(X)

        if self.verbose:
            print(f"Predicting {X.shape[0]} samples...")

        # OPF test cost: min_i max(C(i), d(x, X_train[i])).
        # Compute Euclidean distances using the squared-norm identity.
        test_norms = cp.sum(X * X, axis=1, keepdims=True)
        train_norms = cp.sum(self.X_train_ * self.X_train_, axis=1)[None, :]
        squared_distances = test_norms + train_norms - 2 * (X @ self.X_train_.T)
        distances = cp.sqrt(cp.maximum(squared_distances, 0))
        path_costs = cp.maximum(distances, self.train_costs_[None, :])
        indices = cp.argmin(path_costs, axis=1)

        return self.train_labels_[indices]

    def score(self, X: Union[np.ndarray, cp.ndarray, torch.Tensor], y: Union[np.ndarray, cp.ndarray, torch.Tensor]) -> float:
        y_pred = self.predict(X)
        y = self._to_cupy(y)
        accuracy = cp.mean(y_pred == y)
        return float(accuracy.get() if hasattr(accuracy, 'get') else accuracy)

    def _build_knn_graph(self, X: cp.ndarray) -> cudf.DataFrame:
        n_samples = X.shape[0]
        knn = NearestNeighbors(n_neighbors=self.k + 1)
        X_np = cp.asnumpy(X)
        knn.fit(X_np)
        distances, indices = knn.kneighbors(X_np)

        sources, destinations, weights = [], [], []
        for i in range(n_samples):
            for j in range(1, self.k + 1):
                sources.append(i)
                destinations.append(int(indices[i, j]))
                weights.append(float(distances[i, j]))

        return cudf.DataFrame({'src': sources, 'dst': destinations, 'weight': weights})

    def _build_complete_graph(self, X: cp.ndarray) -> cudf.DataFrame:
        import torch
        n_samples = X.shape[0]

        X_t = torch.as_tensor(
            cp.asnumpy(X),
            dtype=torch.float64,
            device='cuda' if torch.cuda.is_available() else 'cpu',
        )
        distances = torch.cdist(X_t, X_t, p=2).cpu().numpy()

        nodes = np.arange(n_samples, dtype=np.int32)
        sources = np.repeat(nodes, n_samples)
        destinations = np.tile(nodes, n_samples)
        non_self_edges = sources != destinations
        sources = sources[non_self_edges]
        destinations = destinations[non_self_edges]
        weights = distances[sources, destinations]

        return cudf.DataFrame({'src': sources, 'dst': destinations, 'weight': weights})

    def _compute_mst(self, edge_df: cudf.DataFrame) -> cudf.DataFrame:
        edge_df['src'] = edge_df['src'].astype('int32')
        edge_df['dst'] = edge_df['dst'].astype('int32')
        if self.weighted and 'weight' in edge_df.columns:
            edge_df['weight'] = edge_df['weight'].astype('float64')
        
        G = self._edges_to_graph(edge_df)
        
        if self.weighted and 'weight' in edge_df.columns:
            mst_graph = cugraph.minimum_spanning_tree(G, weight='weight')
        else:
            mst_graph = cugraph.minimum_spanning_tree(G)
        
        mst_edges = mst_graph.view_edge_list()
        mst_edges['src'] = mst_edges['src'].astype('int32')
        mst_edges['dst'] = mst_edges['dst'].astype('int32')
        if 'weight' in mst_edges.columns:
            mst_edges['weight'] = mst_edges['weight'].astype('float64')
        
        return mst_edges

    def _edges_to_graph(self, edge_df: cudf.DataFrame) -> cugraph.Graph:
        G = cugraph.Graph(directed=False)
        kwargs = {'source': 'src', 'destination': 'dst'}
        if self.weighted and 'weight' in edge_df.columns:
            kwargs['weight'] = 'weight'
        G.from_cudf_edgelist(edge_df, **kwargs)
        return G

    def _select_prototypes(self, X: cp.ndarray, y: cp.ndarray, mst: cudf.DataFrame) -> cp.ndarray:
        if self.prototype_strategy == 'density':
            prototypes = self._select_density_prototypes(X, y, mst)
        elif self.prototype_strategy == 'random':
            prototypes = self._select_random_prototypes(y)
        elif self.prototype_strategy == 'neighbor':
            prototypes = self._select_neighbor_prototypes(y, mst)
        elif self.prototype_strategy == 'hard':
            prototypes = self._select_hard_prototypes()
        else:
            raise ValueError(f"Unknown prototype_strategy: {self.prototype_strategy}")
            
        return cp.array(prototypes, dtype=cp.int32)

    def _select_density_prototypes(self, X: cp.ndarray, y: cp.ndarray, mst: cudf.DataFrame) -> List[int]:
        n_samples = X.shape[0]
        degrees = cp.zeros(n_samples, dtype=cp.int32)
        
        for _, row in mst.to_pandas().iterrows():
            degrees[int(row['src'])] += 1
            degrees[int(row['dst'])] += 1

        prototypes = []
        for cls in cp.unique(y):
            class_indices = cp.where(y == cls)[0]
            if len(class_indices) > 0:
                best_idx = cp.argmax(degrees[class_indices])
                prototypes.append(int(class_indices[best_idx]))
        return prototypes

    def _select_random_prototypes(self, y: cp.ndarray) -> List[int]:
        prototypes = []
        for cls in cp.unique(y):
            class_indices = cp.where(y == cls)[0]
            if len(class_indices) > 0:
                idx = int(cp.random.randint(0, len(class_indices)))
                prototypes.append(int(class_indices[idx]))
        return prototypes

    def _select_neighbor_prototypes(self, y: cp.ndarray, mst: cudf.DataFrame) -> List[int]:
        stack = [0]
        prototypes = set()
        visited = set()
        
        while stack:
            node = stack.pop()
            if node not in visited:
                visited.add(node)
                neighbors = (mst[mst['src'] == node]['dst'].to_arrow().to_pylist() + 
                             mst[mst['dst'] == node]['src'].to_arrow().to_pylist())
                stack.extend(neighbors)
                for neighbor in neighbors:
                    if y[neighbor] != y[node]:
                        prototypes.add(neighbor)
        return list(prototypes)

    def _select_hard_prototypes(self) -> List[int]:
        if self.prototype_indices is not None:
            return self.prototype_indices
        raise ValueError("For 'hard' prototype_strategy, prototype_indices must be provided.")

    def _propagate_labels(self, mst: cudf.DataFrame, prototypes: cp.ndarray, y: cp.ndarray) -> cp.ndarray:
        n_nodes = len(y)
        labels = cp.full(n_nodes, -1, dtype=y.dtype)
        if n_nodes == 0:
            self.train_costs_ = cp.empty(0, dtype=cp.float64)
            return labels
        if n_nodes == 1:
            labels[0] = y[0]
            self.train_costs_ = cp.zeros(1, dtype=cp.float64)
            return labels

        graph = (
            self.mst_graph_
            if self.mst_graph_ is not None
            else self._edges_to_graph(mst)
        )
        traversal = cugraph.bfs(graph, start=0)

        vertices = traversal['vertex'].to_cupy().astype(cp.int64)
        parents = cp.full(n_nodes, -1, dtype=cp.int64)
        depths = cp.full(n_nodes, -1, dtype=cp.int64)
        parents[vertices] = traversal['predecessor'].to_cupy()
        depths[vertices] = traversal['distance'].to_cupy()

        prototypes = cp.asarray(prototypes, dtype=cp.int64).reshape(-1)
        prototype_mask = cp.zeros(n_nodes, dtype=cp.bool_)
        prototype_mask[prototypes] = True
        best_cost = cp.full(n_nodes, cp.inf, dtype=cp.float64)
        best_prototype = cp.full(n_nodes, -1, dtype=cp.int64)
        best_cost[prototypes] = 0.0
        best_prototype[prototypes] = prototypes

        src = mst['src'].to_cupy().astype(cp.int64)
        dst = mst['dst'].to_cupy().astype(cp.int64)
        if 'weight' in mst.columns:
            edge_weights = mst['weight'].to_cupy().astype(cp.float64)
        else:
            edge_weights = cp.ones(len(mst), dtype=cp.float64)

        # Store each tree edge's weight by its child vertex.
        src_is_child = parents[src] == dst
        dst_is_child = parents[dst] == src
        valid_edges = src_is_child | dst_is_child
        children = cp.where(
            src_is_child[valid_edges], src[valid_edges], dst[valid_edges]
        )
        child_weights = cp.zeros(n_nodes, dtype=cp.float64)
        child_weights[children] = edge_weights[valid_edges]

        max_depth = int(depths.max().item())
        sentinel = cp.iinfo(cp.int64).max

        for depth in range(max_depth, 0, -1):
            child_nodes = cp.flatnonzero(depths == depth)
            parent_nodes = parents[child_nodes]
            candidate_costs = cp.maximum(
                best_cost[child_nodes], child_weights[child_nodes]
            )

            reduced_costs = cp.full(n_nodes, cp.inf, dtype=cp.float64)
            cp.minimum.at(reduced_costs, parent_nodes, candidate_costs)
            candidate_prototypes = cp.where(
                candidate_costs == reduced_costs[parent_nodes],
                best_prototype[child_nodes],
                sentinel,
            )
            reduced_prototypes = cp.full(n_nodes, sentinel, dtype=cp.int64)
            cp.minimum.at(reduced_prototypes, parent_nodes, candidate_prototypes)

            improve = (
                ~prototype_mask
                & (
                    (reduced_costs < best_cost)
                    | (
                        (reduced_costs == best_cost)
                        & (reduced_prototypes < best_prototype)
                    )
                )
            )
            best_cost[improve] = reduced_costs[improve]
            best_prototype[improve] = reduced_prototypes[improve]

        for depth in range(1, max_depth + 1):
            child_nodes = cp.flatnonzero(depths == depth)
            parent_nodes = parents[child_nodes]
            candidate_costs = cp.maximum(
                best_cost[parent_nodes], child_weights[child_nodes]
            )
            candidate_prototypes = best_prototype[parent_nodes]
            improve = (
                ~prototype_mask[child_nodes]
                & (
                    (candidate_costs < best_cost[child_nodes])
                    | (
                        (candidate_costs == best_cost[child_nodes])
                        & (
                            candidate_prototypes
                            < best_prototype[child_nodes]
                        )
                    )
                )
            )
            updated_nodes = child_nodes[improve]
            best_cost[updated_nodes] = candidate_costs[improve]
            best_prototype[updated_nodes] = candidate_prototypes[improve]

        assigned = best_prototype >= 0
        labels[assigned] = y[best_prototype[assigned]]
        self._handle_unvisited_nodes(labels, prototypes, y)
        self.train_costs_ = best_cost
        return labels

    def _handle_unvisited_nodes(self, labels: cp.ndarray, prototypes: cp.ndarray, y: cp.ndarray):
        unvisited = cp.flatnonzero(labels == -1)
        if unvisited.size:
            if self.X_train_ is not None:
                distances = cp.linalg.norm(
                    self.X_train_[unvisited, None, :]
                    - self.X_train_[prototypes][None, :, :],
                    axis=2,
                )
                nearest = cp.argmin(distances, axis=1)
                labels[unvisited] = y[prototypes[nearest]]
            else:
                labels[unvisited] = y[prototypes[0]]

    def get_prototypes(self) -> Tuple[cp.ndarray, cp.ndarray]:
        if self.prototypes_ is None:
            raise RuntimeError("Model must be fitted first.")
        return self.prototypes_, self.prototype_labels_

    def get_labeled_graph(self):
        if self.mst_edges_ is None or self.train_labels_ is None:
            raise RuntimeError("Model must be fitted first.")

        labeled_edges = self.mst_edges_.copy()
        labeled_edges['src_label'] = self.train_labels_[labeled_edges['src']]
        labeled_edges['dst_label'] = self.train_labels_[labeled_edges['dst']]

        return labeled_edges


def create_synthetic_data(n_samples=1000, n_features=20, n_classes=3, random_state=42):
    from sklearn.datasets import make_classification
    
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_classes=n_classes,
        n_informative=n_features - 2,
        n_redundant=1,
        n_repeated=0,
        random_state=random_state
    )
    return X, y


def example_basic(prototype_strategy="density"):
    print("=" * 60)
    print("Basic OPF Example")
    print("=" * 60)

    n_samples = 1000
    n_classes = 3
    X, y = create_synthetic_data(n_samples=n_samples, n_features=20, n_classes=n_classes)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    n_samples = X_train.shape[0]
    n_prototypes = int(n_samples * 0.3)
    torch.manual_seed(42)
    prototype_indices = torch.randperm(n_samples)[:n_prototypes].tolist()
    
    opf = OPFClassifier(
        k=10,
        prototype_strategy=prototype_strategy,
        weighted=True,
        verbose=True,
        store_X=True,
        prototype_indices=prototype_indices,
    )

    opf.fit(X_train, y_train)
    y_pred = opf.predict(X_train)
    acc = accuracy_score(y_train, cp.asnumpy(y_pred))

    opf_torch = CustomSemiSupervisedOPF(
        distance="euclidean",
        prototype_indices=prototype_indices,
        pre_computed_distance=None,
        device=DEVICE
    )
    opf_torch.fit(torch.tensor(X_train, device=DEVICE), torch.tensor(y_train, device=DEVICE))
    preds = opf_torch.predict(torch.tensor(X_train, device=DEVICE))
    acc_opforch = g.opf_accuracy(torch.tensor(y_train, device=DEVICE), preds)

    preds_np = preds.cpu().numpy() if hasattr(preds, 'cpu') else preds
    opf_match = np.mean(cp.asnumpy(y_pred) == preds_np)

    print("========== Accuracies ==========")
    print(f"OPF with MST:       {acc:.4f} -----", end=" ")
    print(f"Match:              {opf_match:.4f}")
    print(f"OPForch:            {acc_opforch:.4f} --┘")

    return opf


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", default="density", choices=["density", "random", "neighbor", "hard"])
    args = parser.parse_args()
    prototype_strategy = args.p

    print(f"Using prototype strategy: {prototype_strategy}")
    example_basic(prototype_strategy)