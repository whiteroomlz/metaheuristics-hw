from __future__ import annotations

import numpy as np

from src.models import CVRPInstance


def compute_distance_matrix(instance: CVRPInstance) -> np.ndarray:
    if instance.edge_weight_type == "EUC_2D":
        if instance.coordinates is None:
            raise ValueError(f"Missing coordinates for {instance.name}")

        coords = instance.coordinates
        diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
        return np.rint(np.sqrt((diff ** 2).sum(axis=2))).astype(np.float64)

    if instance.edge_weight is not None:
        return instance.edge_weight.astype(np.float64)

    if instance.coordinates is None:
        raise ValueError(f"Missing distances for {instance.name}")

    coords = instance.coordinates
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    return np.rint(np.sqrt((diff ** 2).sum(axis=2))).astype(np.float64)
