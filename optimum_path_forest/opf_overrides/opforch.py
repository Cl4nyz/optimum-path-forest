import time
from typing import List, Optional

import torch

import opforch.utils.constants as c
from opforch.core import Subgraph
from opforch.models.supervised import SupervisedOPF
from opforch.utils import logging

logger = logging.get_logger(__name__)


class CustomSemiSupervisedOPF(SupervisedOPF):
    """A CustomSemiSupervisedOPF which implements the semi-supervised version of OPF classifier."""

    def __init__(
        self,
        distance: str = "log_squared_euclidean",
        prototype_indices: Optional[List[int]] = None,
        connectivity_fn: Optional[str] = "fmax",
        pre_computed_distance: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        logger.info("Overriding class: SupervisedOPF -> CustomSemiSupervisedOPF.")

        super(CustomSemiSupervisedOPF, self).__init__(
            distance, pre_computed_distance, device
        )

        self.prototype_indices = prototype_indices if prototype_indices is not None else []
        self.connectivity_fn = connectivity_fn

        logger.info("Class overrided.")

    def fit(
        self,
        X_train: torch.Tensor,
        Y_train: torch.Tensor,
        I_train: Optional[torch.Tensor] = None,
    ) -> None:
        logger.info("Fitting semi-supervised classifier ...")

        start = time.time()

        self.subgraph = Subgraph(X_train, Y_train, I=I_train, device=str(self.device))
        self.subgraph.costs[:] = c.FLOAT_MAX

        if self.prototype_indices:
            proto_tensor = torch.tensor(
                self.prototype_indices, dtype=torch.int64, device=self.device
            )
            self.subgraph.status[proto_tensor] = c.PROTOTYPE
            self.subgraph.costs[proto_tensor] = 0.0
            self.subgraph.preds[proto_tensor] = c.NIL
            self.subgraph.pred_labels[proto_tensor] = self.subgraph.labels[proto_tensor]

        if self.pre_computed_distance:
            dist_matrix = self.pre_distances
        else:
            dist_matrix = self.distance_fn(
                self.subgraph.features, self.subgraph.features
            )

        self._compete(dist_matrix)

        self.subgraph.labels = self.subgraph.pred_labels.clone()
        self.subgraph.trained = True

        end = time.time()

        logger.info("Semi-supervised classifier has been fitted.")
        logger.info("Training time: %s seconds.", end - start)