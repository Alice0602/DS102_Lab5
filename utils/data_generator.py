"""
Data generation utilities for clustering experiments.
"""

import numpy as np


def generate_gaussian_data(
    mean: np.ndarray,
    cov: np.ndarray,
    n_samples: int,
    rng: np.random.RandomState | None = None
) -> np.ndarray:
    """
    Generate samples from a multivariate Gaussian distribution.

    Args:
        mean: Mean vector of shape (n_features,)
        cov: Covariance matrix of shape (n_features, n_features)
        n_samples: Number of samples to generate
        rng: Random state (optional, creates new if not provided)

    Returns:
        Samples of shape (n_samples, n_features)
    """
    if rng is None:
        rng = np.random.RandomState()
    return rng.multivariate_normal(mean, cov, size=n_samples)


def generate_toy_dataset_1(random_state: int | None = None) -> np.ndarray:
    """
    Generate Assignment 1 dataset: 600 points, 3 clusters with equal sizes.

    Each cluster follows N(mu, I) where:
    - Cluster 1: mu = (2, 2)
    - Cluster 2: mu = (8, 3)
    - Cluster 3: mu = (3, 6)
    - Sigma = I (identity matrix)

    Args:
        random_state: Random seed

    Returns:
        Data of shape (600, 2)
    """
    rng = np.random.RandomState(random_state)
    cov = np.eye(2)

    cluster1 = generate_gaussian_data(np.array([2, 2]), cov, 200, rng)
    cluster2 = generate_gaussian_data(np.array([8, 3]), cov, 200, rng)
    cluster3 = generate_gaussian_data(np.array([3, 6]), cov, 200, rng)

    return np.vstack([cluster1, cluster2, cluster3])


def generate_toy_dataset_2(random_state: int | None = None) -> np.ndarray:
    """
    Generate Assignment 2 dataset: 2400 points, 3 clusters with unequal sizes.

    Each cluster follows N(mu, I) where:
    - Cluster 1: mu = (2, 2), n = 1200
    - Cluster 2: mu = (8, 3), n = 200
    - Cluster 3: mu = (3, 6), n = 1000
    - Sigma = I (identity matrix)

    Args:
        random_state: Random seed

    Returns:
        Data of shape (2400, 2)
    """
    rng = np.random.RandomState(random_state)
    cov = np.eye(2)

    cluster1 = generate_gaussian_data(np.array([2, 2]), cov, 1200, rng)
    cluster2 = generate_gaussian_data(np.array([8, 3]), cov, 200, rng)
    cluster3 = generate_gaussian_data(np.array([3, 6]), cov, 1000, rng)

    return np.vstack([cluster1, cluster2, cluster3])


def generate_toy_dataset_3(random_state: int | None = None) -> np.ndarray:
    """
    Generate Assignment 3 dataset: 600 points, 3 clusters with different covariances.

    - Cluster 1: mu = (2, 2), Sigma = [[1, 0], [0, 1]], n = 200
    - Cluster 2: mu = (8, 3), Sigma = [[1, 0], [0, 1]], n = 200
    - Cluster 3: mu = (3, 6), Sigma = [[10, 0], [0, 1]], n = 200

    Args:
        random_state: Random seed

    Returns:
        Data of shape (600, 2)
    """
    rng = np.random.RandomState(random_state)

    cov1 = np.array([[1, 0], [0, 1]])
    cov2 = np.array([[1, 0], [0, 1]])
    cov3 = np.array([[10, 0], [0, 1]])

    cluster1 = generate_gaussian_data(np.array([2, 2]), cov1, 200, rng)
    cluster2 = generate_gaussian_data(np.array([8, 3]), cov2, 200, rng)
    cluster3 = generate_gaussian_data(np.array([3, 6]), cov3, 200, rng)

    return np.vstack([cluster1, cluster2, cluster3])