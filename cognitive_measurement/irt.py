"""Joint MAP calibration of a binary Rasch model on a common respondent panel."""

from dataclasses import dataclass

import numpy as np

from pipeline.common import PipelineError


@dataclass
class RaschFit:
    theta: np.ndarray
    difficulty: np.ndarray
    theta_se: np.ndarray
    difficulty_se: np.ndarray
    iterations: int
    max_gradient: float
    # Blocks of the inverse Hessian representation, used for paired contrasts.
    conditional_variance: np.ndarray
    cross_scaled: np.ndarray
    ability_cov: np.ndarray

    def difficulty_drop(self, before: int, after: int) -> tuple[float, float]:
        """Return b_before - b_after and its joint Laplace standard error."""
        if before == after:
            return 0.0, 0.0
        direction = self.cross_scaled[:, before] - self.cross_scaled[:, after]
        variance = (self.conditional_variance[before] + self.conditional_variance[after]
                    + direction @ self.ability_cov @ direction)
        return float(self.difficulty[before] - self.difficulty[after]), float(np.sqrt(variance))


def fit_rasch(successes, trials, *, ability_sd=2.0, difficulty_sd=2.0) -> RaschFit:
    """Fit P(correct | m,j) = sigmoid(theta[m] - b[j]); counts are models × items.

    Each observed cell has a binomial likelihood. Zero trials denote missing
    cells. Gaussian priors regularize separated items and models. The basis
    enforces sum(theta)=0 throughout optimization, keeping the logit scale fixed.
    """
    y = np.asarray(successes, dtype=float)
    n = np.asarray(trials, dtype=float)
    if n.ndim != 2 or n.shape != y.shape or n.shape[0] < 2 or n.shape[1] < 1:
        raise PipelineError("Need matching model-by-item matrices with at least two models")
    if not (np.isfinite(n).all() and np.isfinite(y).all() and
            ((0 <= y) & (y <= n) & (n == np.floor(n)) & (y == np.floor(y))).all()):
        raise PipelineError("Invalid binomial counts")
    if not (n.any(axis=0).all() and n.any(axis=1).all()):
        raise PipelineError("Remove models and items with no scored responses before fitting")
    if not all(np.isfinite(sd) and sd > 0 for sd in (ability_sd, difficulty_sd)):
        raise PipelineError("Prior standard deviations must be finite and positive")

    observed = (n > 0).astype(float)
    neighbors = (observed @ observed.T) > 0
    reached = neighbors[0].copy()
    while not reached.all():
        expanded = neighbors[reached].any(axis=0)
        if np.array_equal(reached, expanded):
            raise PipelineError("Disconnected response matrix: no common ability scale")
        reached = expanded

    models, items = n.shape
    eye = np.eye(models)
    basis, _ = np.linalg.qr(eye[:, :-1] - eye[:, -1:])
    eta, b = np.zeros(models - 1), np.zeros(items)
    theta_precision, b_precision = 1 / ability_sd**2, 1 / difficulty_sd**2

    def loss(coords, difficulty):
        logits = (basis @ coords)[:, None] - difficulty
        return ((n * np.logaddexp(0.0, logits) - y * logits).sum()
                + 0.5 * (theta_precision * (coords @ coords) + b_precision * (difficulty @ difficulty)))

    for iteration in range(101):
        theta = basis @ eta
        logits = theta[:, None] - b
        p = np.exp(-np.logaddexp(0.0, -logits))
        residual = n * p - y
        grad_eta = basis.T @ residual.sum(axis=1) + theta_precision * eta
        grad_b = -residual.sum(axis=0) + b_precision * b
        max_gradient = max(np.abs(grad_eta).max(), np.abs(grad_b).max())
        w = n * p * (1.0 - p)
        # Eliminate the diagonal item block. Only a (models-1) square solve is needed.
        inv_diag = 1.0 / (w.sum(axis=0) + b_precision)
        cross = -basis.T @ w
        scaled = cross * inv_diag
        info = basis.T @ (w.sum(axis=1)[:, None] * basis) + theta_precision * np.eye(models - 1)
        schur = info - scaled @ cross.T
        if max_gradient < 1e-7:
            cov = np.linalg.solve(schur, np.eye(models - 1))
            theta_se = np.sqrt(np.sum((basis @ cov) * basis, axis=1))
            b_se = np.sqrt(inv_diag + np.sum((cov @ scaled) * scaled, axis=0))
            return RaschFit(theta, b, theta_se, b_se, iteration, float(max_gradient), inv_diag, scaled, cov)
        step_eta = np.linalg.solve(schur, grad_eta - scaled @ grad_b)
        step_b = inv_diag * (grad_b - cross.T @ step_eta)
        current_loss = loss(eta, b)
        decrease = grad_eta @ step_eta + grad_b @ step_b
        rate = 1.0
        for _ in range(30):
            next_eta, next_b = eta - rate * step_eta, b - rate * step_b
            if loss(next_eta, next_b) <= current_loss - 1e-4 * rate * decrease + 1e-12:
                eta, b = next_eta, next_b
                break
            rate *= 0.5
        else:
            raise PipelineError("Rasch line search failed to reduce the objective")
    raise PipelineError("Rasch optimizer did not converge")
