"""
K-Means Clustering algorithm implementation using Numpy.
"""

import numpy as np
from src.base_clustering import BaseClustering


class KMeans(BaseClustering):
    """
    K-Means clustering algorithm.

    The algorithm works by:
    1. Randomly initializing k centroids
    2. Assigning each data point to the nearest centroid (E-step)
    3. Recomputing centroids as the mean of assigned points (M-step)
    4. Repeating until convergence
    """

    def __init__(self, n_clusters: int = 3, max_iter: int = 100, tol: float = 1e-4, random_state: int | None = None):
        """
        Initialize K-Means.

        Args:
            n_clusters: Number of clusters to find
            max_iter: Maximum number of iterations
            tol: Tolerance for convergence
            random_state: Random seed for reproducibility
        """
        super().__init__(n_clusters, max_iter, tol, random_state)
        self._centroids = None

    def fit(self, X: np.ndarray) -> 'KMeans':
        """
        Fit K-Means to the input data using EM algorithm.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            self
        """
        n_samples, n_features = X.shape

        # Initialize centroids randomly from data points
        indices = self._rng.choice(n_samples, size=self.n_clusters, replace=False)
        self._centroids = X[indices].copy()

        prev_centroids = None
        self._labels = np.zeros(n_samples, dtype=int)

        for iteration in range(self.max_iter):
            # E-step: Assign each point to the nearest centroid
            distances = self._compute_distances(X)
            self._labels = np.argmin(distances, axis=1)

            # M-step: Recompute centroids
            new_centroids = np.zeros_like(self._centroids)
            for k in range(self.n_clusters):
                cluster_points = X[self._labels == k]
                if len(cluster_points) > 0:
                    new_centroids[k] = cluster_points.mean(axis=0)
                else:
                    # Handle empty cluster by reinitializing
                    idx = self._rng.randint(n_samples)
                    new_centroids[k] = X[idx]

            self._centroids = new_centroids
            self._n_iterations = iteration + 1

            # Check for convergence
            if prev_centroids is not None:
                shift = np.linalg.norm(new_centroids - prev_centroids)
                if shift < self.tol:
                    break

            prev_centroids = self._centroids.copy()

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            Cluster labels of shape (n_samples,)
        """
        if self._centroids is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        distances = self._compute_distances(X)
        return np.argmin(distances, axis=1)

    def _compute_distances(self, X: np.ndarray) -> np.ndarray:
        """
        Compute squared Euclidean distances between data points and centroids.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            Distances of shape (n_samples, n_clusters)
        """
        # (a - b)^2 = a^2 - 2ab + b^2
        X_sq = np.sum(X ** 2, axis=1, keepdims=True)  # (n_samples, 1)
        centroids_sq = np.sum(self._centroids ** 2, axis=1)  # (n_clusters,)
        cross = X @ self._centroids.T  # (n_samples, n_clusters)

        distances = X_sq - 2 * cross + centroids_sq
        return distances

    @property
    def centroids_(self) -> np.ndarray:
        """Centroid positions."""
        if self._centroids is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        return self._centroids

    def inertia(self, X: np.ndarray) -> float:
        """
        Compute the inertia (sum of squared distances to nearest centroid).

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            Inertia value
        """
        labels = self.predict(X)
        inertia = 0.0
        for k in range(self.n_clusters):
            cluster_points = X[labels == k]
            if len(cluster_points) > 0:
                inertia += np.sum((cluster_points - self._centroids[k]) ** 2)
        return inertia