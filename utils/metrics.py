"""
Clustering evaluation metrics.
"""

import numpy as np


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute Silhouette coefficient for clustering.

    The silhouette coefficient measures how similar a point is to its own cluster
    compared to other clusters. Range: [-1, 1], higher is better.

    Args:
        X: Data points of shape (n_samples, n_features)
        labels: Cluster labels

    Returns:
        Mean silhouette coefficient
    """
    n_samples = X.shape[0]
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)

    if n_clusters == 1 or n_clusters >= n_samples:
        return 0.0

    silhouette_values = np.zeros(n_samples)

    for i in range(n_samples):
        # a(i): mean distance to other points in same cluster
        same_cluster = labels == labels[i]
        same_cluster[i] = False  # Exclude self

        if np.sum(same_cluster) == 0:
            silhouette_values[i] = 0
            continue

        a_i = np.mean(np.linalg.norm(X[same_cluster] - X[i], axis=1))

        # b(i): min of mean distances to points in other clusters
        b_i = np.inf
        for label in unique_labels:
            if label == labels[i]:
                continue
            other_cluster = labels == label
            if np.sum(other_cluster) > 0:
                mean_dist = np.mean(np.linalg.norm(X[other_cluster] - X[i], axis=1))
                b_i = min(b_i, mean_dist)

        if b_i == np.inf:
            silhouette_values[i] = 0
        else:
            silhouette_values[i] = (b_i - a_i) / max(a_i, b_i)

    return np.mean(silhouette_values)
