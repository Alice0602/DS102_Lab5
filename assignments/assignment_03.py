"""
Assignment 3: K-Means with different covariance structures.

Generate a toy dataset having 600 data points:
- 200 points from N((2, 2), Sigma1) where Sigma1 = [[1, 0], [0, 1]]
- 200 points from N((8, 3), Sigma1) where Sigma1 = [[1, 0], [0, 1]]
- 200 points from N((3, 6), Sigma2) where Sigma2 = [[10, 0], [0, 1]]

Implement K-means with EM and analyze the effect of different covariance structures.
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
parent_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(parent_dir))

from src.kmeans import KMeans
from utils.data_generator import generate_toy_dataset_3
from utils.visualization import plot_clusters


def main():
    print("=" * 60)
    print("ASSIGNMENT 3: K-Means with Different Covariance Structures")
    print("=" * 60)

    # Generate dataset
    X = generate_toy_dataset_3(random_state=42)
    print(f"\nDataset shape: {X.shape}")
    print(f"Dataset range: x ∈ [{X[:, 0].min():.2f}, {X[:, 0].max():.2f}], "
          f"y ∈ [{X[:, 1].min():.2f}, {X[:, 1].max():.2f}]")

    # Run K-Means
    print("\n--- K-Means Results ---")
    kmeans = KMeans(n_clusters=3, max_iter=100, random_state=42)
    kmeans.fit(X)

    print(f"Number of iterations: {kmeans._n_iterations}")
    print(f"Centroids:\n{kmeans.centroids_}")
    print(f"Inertia: {kmeans.inertia(X):.4f}")

    # Count points per cluster
    print("\nPoints per cluster:")
    for k in range(3):
        count = np.sum(kmeans.labels_ == k)
        print(f"  Cluster {k}: {count} points ({100*count/len(X):.1f}%)")

    # Visualize result
    plot_clusters(X, kmeans.labels_, kmeans.centroids_,
                  title="K-Means Result (Different Covariances)", save=True)


    return kmeans


if __name__ == "__main__":
    main()