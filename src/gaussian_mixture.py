"""
Gaussian Mixture Model (GMM) implementation using Numpy and EM algorithm.
"""

import numpy as np
from scipy.special import logsumexp
from src.base_clustering import BaseClustering


class GaussianMixture(BaseClustering):
    """
    Gaussian Mixture Model with Expectation-Maximization (EM) algorithm.

    The model represents data as a mixture of k Gaussian distributions:
    p(x) = sum_{k=1}^{K} pi_k * N(x | mu_k, Sigma_k)

    where:
        - pi_k: mixing coefficients (prior probabilities)
        - mu_k: mean of k-th Gaussian
        - Sigma_k: covariance matrix of k-th Gaussian
    """

    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 100,
        tol: float = 1e-4,
        random_state: int | None = None,
        reg_covr: float = 1e-6
    ):
        """
        Initialize Gaussian Mixture Model.

        Args:
            n_clusters: Number of Gaussian components
            max_iter: Maximum number of EM iterations
            tol: Tolerance for convergence
            random_state: Random seed for reproducibility
            reg_covr: Regularization parameter for covariance matrices
                      (adds this value to diagonal for numerical stability)
        """
        super().__init__(n_clusters, max_iter, tol, random_state)
        self.reg_covr = reg_covr

        # Model parameters (set during fit)
        self._weights = None      # mixing coefficients pi_k
        self._means = None        # mean vectors mu_k
        self._covars = None       # covariance matrices Sigma_k
        self._gamma = None        # responsibilities gamma_k(x_n)
        self._log_likelihood = None

    def fit(self, X: np.ndarray) -> 'GaussianMixture':
        """
        Fit GMM to data using EM algorithm.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            self
        """
        n_samples, n_features = X.shape

        # Initialize parameters randomly
        self._initialize_parameters(X, n_features)

        prev_log_likelihood = -np.inf

        for iteration in range(self.max_iter):
            # E-step: Compute responsibilities gamma_k(x_n)
            self._e_step(X)

            # M-step: Update parameters
            self._m_step(X)

            # Compute log-likelihood
            self._log_likelihood = self._compute_log_likelihood(X)

            # Check convergence
            self._n_iterations = iteration + 1
            if abs(self._log_likelihood - prev_log_likelihood) < self.tol:
                break

            prev_log_likelihood = self._log_likelihood

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            Cluster labels of shape (n_samples,)
        """
        if self._weights is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        self._e_step(X)
        return np.argmax(self._gamma, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict posterior probabilities for each component.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            Posterior probabilities of shape (n_samples, n_clusters)
        """
        if self._weights is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        self._e_step(X)
        return self._gamma

    def score(self, X: np.ndarray) -> float:
        """
        Compute log-likelihood of the data.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            Log-likelihood value
        """
        return self._compute_log_likelihood(X)

    def _initialize_parameters(self, X: np.ndarray, n_features: int):
        """Initialize model parameters randomly."""
        n_samples = X.shape[0]

        # Initialize weights uniformly
        self._weights = np.ones(self.n_clusters) / self.n_clusters

        # Initialize means by randomly selecting data points
        indices = self._rng.choice(n_samples, size=self.n_clusters, replace=False)
        self._means = X[indices]

        # Initialize covariances to identity matrices
        self._covars = np.array([np.eye(n_features) for _ in range(self.n_clusters)])

        # Initialize responsibilities
        self._gamma = np.zeros((n_samples, self.n_clusters))

    def _e_step(self, X: np.ndarray):
        """
        E-step: Compute responsibilities (posterior probabilities).

        gamma_k(x_n) = p(k | x_n) = pi_k * N(x_n | mu_k, Sigma_k) / sum_m pi_m * N(x_n | mu_m, Sigma_m)
        """
        n_samples = X.shape[0]

        # Compute log of weighted likelihoods for each component
        log_weighted_likelihoods = np.zeros((n_samples, self.n_clusters))

        for k in range(self.n_clusters):
            log_weighted_likelihoods[:, k] = (
                np.log(self._weights[k]) +
                self._log_gaussian(X, self._means[k], self._covars[k])
            )

        # Use log-sum-exp trick for numerical stability
        log_sum = logsumexp(log_weighted_likelihoods, axis=1, keepdims=True)

        # Compute responsibilities in log space, then exponentiate
        log_gamma = log_weighted_likelihoods - log_sum
        self._gamma = np.exp(log_gamma)

    def _m_step(self, X: np.ndarray):
        """
        M-step: Update parameters using responsibilities.
        """
        n_samples, n_features = X.shape

        # Effective number of points per cluster
        Nk = self._gamma.sum(axis=0)  # shape: (n_clusters,)

        # Update weights: pi_k = N_k / N
        self._weights = Nk / n_samples

        # Update means: mu_k = sum_n gamma_k(x_n) * x_n / N_k
        self._means = (self._gamma.T @ X) / Nk[:, np.newaxis]

        # Update covariances: Sigma_k = sum_n gamma_k(x_n) * (x_n - mu_k)(x_n - mu_k)^T / N_k
        for k in range(self.n_clusters):
            diff = X - self._means[k]  # (n_samples, n_features)
            weighted_diff = self._gamma[:, k:k+1] * diff  # (n_samples, n_features)
            self._covars[k] = (weighted_diff.T @ diff) / Nk[k]

            # Add regularization for numerical stability
            self._covars[k] += self.reg_covr * np.eye(n_features)

    def _log_gaussian(self, X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """
        Compute log of multivariate Gaussian probability density.

        Args:
            X: Data points of shape (n_samples, n_features)
            mean: Mean vector of shape (n_features,)
            cov: Covariance matrix of shape (n_features, n_features)

        Returns:
            Log probabilities of shape (n_samples,)
        """
        n_features = X.shape[1]

        # Compute inverse and determinant using Cholesky decomposition
        try:
            L = np.linalg.cholesky(cov)
            log_det = 2 * np.sum(np.log(np.diag(L)))
            cov_inv = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            # Fallback if Cholesky fails
            cov_reg = cov + 1e-6 * np.eye(n_features)
            L = np.linalg.cholesky(cov_reg)
            log_det = 2 * np.sum(np.log(np.diag(L)))
            cov_inv = np.linalg.inv(cov_reg)

        # Compute Mahalanobis distance
        diff = X - mean  # (n_samples, n_features)
        mahal_sq = np.sum(diff @ cov_inv * diff, axis=1)  # (n_samples,)

        # Log of Gaussian PDF
        log_prob = -0.5 * (
            n_features * np.log(2 * np.pi) +
            log_det +
            mahal_sq
        )

        return log_prob

    def _compute_log_likelihood(self, X: np.ndarray) -> float:
        """
        Compute log-likelihood of the data.

        log p(X | parameters) = sum_n log [ sum_k pi_k * N(x_n | mu_k, Sigma_k) ]
        """
        n_samples = X.shape[0]

        log_weighted_likelihoods = np.zeros((n_samples, self.n_clusters))

        for k in range(self.n_clusters):
            log_weighted_likelihoods[:, k] = (
                np.log(self._weights[k] + 1e-300) +
                self._log_gaussian(X, self._means[k], self._covars[k])
            )

        # Log-sum-exp trick
        return np.sum(logsumexp(log_weighted_likelihoods, axis=1))

    @property
    def weights_(self) -> np.ndarray:
        """Mixing coefficients."""
        if self._weights is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        return self._weights

    @property
    def means_(self) -> np.ndarray:
        """Component means."""
        if self._means is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        return self._means

    @property
    def covars_(self) -> np.ndarray:
        """Component covariance matrices."""
        if self._covars is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        return self._covars