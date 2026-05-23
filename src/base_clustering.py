"""
Base class for clustering algorithms.
"""

from abc import ABC, abstractmethod
import numpy as np


class BaseClustering(ABC):
    """Abstract base class for all clustering algorithms."""

    def __init__(self, n_clusters: int, max_iter: int = 100, tol: float = 1e-4, random_state: int | None = None):
        """
        Initialize base clustering algorithm.

        Args:
            n_clusters: Number of clusters to find
            max_iter: Maximum number of iterations
            tol: Tolerance for convergence
            random_state: Random seed for reproducibility
        """
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self._rng = np.random.RandomState(random_state)
        self._labels = None
        self._n_iterations = 0

    @abstractmethod
    def fit(self, X: np.ndarray) -> 'BaseClustering':
        """
        Fit the clustering model to data X.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            self
        """
        pass

    @property
    def labels_(self) -> np.ndarray:
        """Cluster labels for each data point."""
        if self._labels is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        return self._labels

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            Cluster labels of shape (n_samples,)
        """
        pass