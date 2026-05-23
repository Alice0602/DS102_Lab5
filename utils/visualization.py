"""
Visualization utilities for clustering experiments.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def ensure_output_dir():
    """Ensure output directory exists."""
    output_dir = Path(__file__).parent.parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    return output_dir


def plot_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray | None = None,
    title: str = "Clustering Results",
    save: bool = True
) -> plt.Figure:
    """
    Plot clustered data points.

    Args:
        X: Data points of shape (n_samples, 2)
        labels: Cluster labels of shape (n_samples,)
        centroids: Centroid positions of shape (n_clusters, 2)
        title: Plot title
        save: Whether to save the figure

    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot data points colored by cluster
    scatter = ax.scatter(
        X[:, 0], X[:, 1],
        c=labels,
        cmap='viridis',
        alpha=0.6,
        s=20
    )

    # Plot centroids if provided
    if centroids is not None:
        ax.scatter(
            centroids[:, 0], centroids[:, 1],
            c='red',
            marker='X',
            s=200,
            edgecolors='black',
            linewidths=2,
            label='Centroids'
        )
        ax.legend()

    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    if save:
        output_dir = ensure_output_dir()
        filepath = output_dir / f"{title.replace(' ', '_')}.png"
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        print(f"Saved: {filepath}")

    return fig


def plot_gmm_components(
    X: np.ndarray,
    labels: np.ndarray,
    means: np.ndarray,
    covars: np.ndarray,
    title: str = "GMM Clustering Results",
    save: bool = True
) -> plt.Figure:
    """
    Plot GMM results with covariance ellipses.

    Args:
        X: Data points of shape (n_samples, 2)
        labels: Cluster labels
        means: Component means
        covars: Component covariance matrices
        title: Plot title
        save: Whether to save the figure

    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot data points
    scatter = ax.scatter(
        X[:, 0], X[:, 1],
        c=labels,
        cmap='viridis',
        alpha=0.5,
        s=15
    )

    # Plot Gaussian components
    for k in range(len(means)):
        mean = means[k]
        cov = covars[k]

        # Compute eigenvalues and eigenvectors for ellipse
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
        width, height = 2 * np.sqrt(eigenvalues) * 3  # 3-sigma ellipse

        # Draw ellipse
        from matplotlib.patches import Ellipse
        ellipse = Ellipse(
            mean,
            width, height,
            angle=angle,
            edgecolor='red',
            facecolor='none',
            linewidth=2,
            linestyle='--'
        )
        ax.add_patch(ellipse)

        # Plot mean
        ax.scatter(mean[0], mean[1], c='red', marker='X', s=150, edgecolors='black')

    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    if save:
        output_dir = ensure_output_dir()
        filepath = output_dir / f"{title.replace(' ', '_')}.png"
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        print(f"Saved: {filepath}")

    return fig


def compare_initializations(
    X: np.ndarray,
    results: list[dict],
    title: str = "K-Means with Different Initializations",
    save: bool = True
) -> plt.Figure:
    """
    Compare K-Means results with different random initializations.

    Args:
        X: Data points
        results: List of dicts with keys 'labels', 'centroids', 'inertia'
        title: Plot title
        save: Whether to save the figure

    Returns:
        matplotlib Figure
    """
    n_runs = len(results)
    cols = min(3, n_runs)
    rows = (n_runs + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))

    if n_runs == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)

    for i, (ax, result) in enumerate(zip(axes.flat, results)):
        if i >= n_runs:
            ax.set_visible(False)
            continue

        scatter = ax.scatter(X[:, 0], X[:, 1], c=result['labels'], cmap='viridis', alpha=0.6, s=20)
        ax.scatter(result['centroids'][:, 0], result['centroids'][:, 1],
                   c='red', marker='X', s=200, edgecolors='black', linewidths=2)
        ax.set_title(f'Run {i+1}: Inertia = {result["inertia"]:.2f}')
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
        ax.grid(True, alpha=0.3)

    # Remove unused subplots
    for i in range(n_runs, len(axes.flat)):
        axes.flat[i].set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save:
        output_dir = ensure_output_dir()
        filepath = output_dir / "kmeans_initialization_comparison.png"
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        print(f"Saved: {filepath}")

    return fig