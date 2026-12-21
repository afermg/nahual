"""Nucleus locations in the native image's zero-based pixel frame."""

import numpy as np


def nuclei_centroids(mask):
    """Return sorted positive instance IDs and zero-based (x, y) pixel centers."""
    if (
        mask.ndim != 2
        or mask.dtype not in (np.dtype("uint16"), np.dtype("uint32"))
        or min(mask.shape) < 2
    ):
        raise ValueError(
            "Expected an unsigned 16- or 32-bit YX nucleus instance-label image"
        )
    rows, columns = np.nonzero(mask)
    ids, labels = np.unique(mask[rows, columns], return_inverse=True)
    counts = np.bincount(labels)
    centers = (
        np.column_stack(
            (
                np.bincount(labels, weights=columns),
                np.bincount(labels, weights=rows),
            )
        )
        / counts[:, None]
    )
    return ids, centers
