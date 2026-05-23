"""
Assignment 4: Gaussian Mixture Model with EM algorithm.

Use Numpy only to implement the Gaussian Mixture Model.
Train the GMM with EM method.
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
parent_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(parent_dir))

from src.gaussian_mixture import GaussianMixture
from utils.data_generator import generate_toy_dataset_1
from utils.visualization import plot_clusters, plot_gmm_components
from utils.metrics import silhouette_score


def main():
    print("=" * 60)
    print("ASSIGNMENT 4: Gaussian Mixture Model with EM")
    print("=" * 60)

    # Generate dataset (same as Assignment 1 for comparison)
    X = generate_toy_dataset_1(random_state=42)
    print(f"\nDataset shape: {X.shape}")
    print(f"Dataset range: x ∈ [{X[:, 0].min():.2f}, {X[:, 0].max():.2f}], "
          f"y ∈ [{X[:, 1].min():.2f}, {X[:, 1].max():.2f}]")

    # Fit GMM
    print("\n--- GMM Training ---")
    gmm = GaussianMixture(n_clusters=3, max_iter=100, random_state=42)
    gmm.fit(X)

    print(f"Number of iterations: {gmm._n_iterations}")
    print(f"Log-likelihood: {gmm._log_likelihood:.4f}")

    # Get predictions
    labels = gmm.predict(X)

    # Print model parameters
    print("\n--- Model Parameters ---")
    print("\nMixing coefficients (weights):")
    for k, w in enumerate(gmm.weights_):
        print(f"  π_{k} = {w:.4f}")

    print("\nMeans:")
    for k, mu in enumerate(gmm.means_):
        print(f"  μ_{k} = ({mu[0]:.4f}, {mu[1]:.4f})")

    print("\nCovariances:")
    for k, cov in enumerate(gmm.covars_):
        print(f"  Σ_{k} = [[{cov[0, 0]:.4f}, {cov[0, 1]:.4f}], "
              f"         [{cov[1, 0]:.4f}, {cov[1, 1]:.4f}]]")

    # Count points per cluster
    print("\n--- Cluster Distribution ---")
    for k in range(3):
        count = np.sum(labels == k)
        print(f"  Cluster {k}: {count} points ({100*count/len(X):.1f}%)")

    # Calculate metrics
    print("\n--- Evaluation Metrics ---")
    sil_score = silhouette_score(X, labels)
    print(f"Silhouette Score: {sil_score:.4f}")

    # Visualize results
    print("\n--- Visualizations ---")
    plot_clusters(X, labels, gmm.means_,
                  title="GMM Clustering Result", save=True)
    plot_gmm_components(X, labels, gmm.means_, gmm.covars_,
                        title="GMM with Covariance Ellipses", save=True)


    return gmm


if __name__ == "__main__":
    main()