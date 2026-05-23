"""
Assignment 1: K-Means with equal cluster sizes.

Generate a toy dataset having 600 data points:
- 200 points from N((2, 2), I)
- 200 points from N((8, 3), I)
- 200 points from N((3, 6), I)

Implement K-means with EM and analyze the effect of random centroid initialization.
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
parent_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(parent_dir))

from src.kmeans import KMeans
from utils.data_generator import generate_toy_dataset_1
from utils.visualization import plot_clusters, compare_initializations


def main():
    print("=" * 60)
    print("ASSIGNMENT 1: K-Means with Equal Cluster Sizes")
    print("=" * 60)

    # Generate dataset
    X = generate_toy_dataset_1(random_state=42)
    print(f"\nDataset shape: {X.shape}")
    print(f"Dataset range: x ∈ [{X[:, 0].min():.2f}, {X[:, 0].max():.2f}], "
          f"y ∈ [{X[:, 1].min():.2f}, {X[:, 1].max():.2f}]")

    # Run K-Means with single initialization
    print("\n--- Single Run ---")
    kmeans = KMeans(n_clusters=3, max_iter=100, random_state=42)
    kmeans.fit(X)

    print(f"Number of iterations: {kmeans._n_iterations}")
    print(f"Centroids:\n{kmeans.centroids_}")
    print(f"Inertia: {kmeans.inertia(X):.4f}")

    # Count points per cluster
    for k in range(3):
        count = np.sum(kmeans.labels_ == k)
        print(f"Cluster {k}: {count} points")

    # Visualize result
    plot_clusters(X, kmeans.labels_, kmeans.centroids_,
                  title="K-Means Result (Single Run)", save=True)

    # Analyze effect of random initialization
    print("\n--- Analyzing Effect of Random Initialization ---")
    n_runs = 5
    results = []

    for i in range(n_runs):
        kmeans = KMeans(n_clusters=3, max_iter=100, random_state=i)
        kmeans.fit(X)
        inertia = kmeans.inertia(X)
        results.append({
            'labels': kmeans.labels_,
            'centroids': kmeans.centroids_,
            'inertia': inertia,
            'iterations': kmeans._n_iterations
        })
        print(f"Run {i+1}: Inertia = {inertia:.4f}, Iterations = {kmeans._n_iterations}")

    # Compare results
    inertias = [r['inertia'] for r in results]
    print(f"\nStatistics over {n_runs} runs:")
    print(f"  Min inertia: {min(inertias):.4f}")
    print(f"  Max inertia: {max(inertias):.4f}")
    print(f"  Mean inertia: {np.mean(inertias):.4f}")
    print(f"  Std inertia: {np.std(inertias):.4f}")

    # Visualize comparisons
    compare_initializations(X, results, title="K-Means: Effect of Random Initialization", save=True)


    return results


if __name__ == "__main__":
    main()