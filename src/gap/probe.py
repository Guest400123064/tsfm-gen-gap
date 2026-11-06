"""Band projection and retention metrics for pure-tone probes.

Conventions
-----------
- A band ``b`` means ``b`` cycles per ``k`` samples (``k = 32`` by default).
- A tone reads ``x(t) = a*cos(2*pi*b*t/k + phi)``; unit power means
  ``a = sqrt(2)``.
- ``project`` returns the complex coefficient ``z`` such that the band-``b``
  projection of ``x`` is ``Re[z * exp(i*2*pi*b*t/k)]``; a tone at band ``b``
  with phase ``phi`` reads ``z = a * exp(i*phi)``.
- ``retention`` is phase-blind: 1 for a perfect continuation, 0 for a blank.
- ``khat`` is the complex amplitude ratio; ``delta_k = |khat - 1|`` includes
  the phase error (0 = perfect, 1 = zero output, 2 = sign flip).
- For fractional bands the projection is a least-squares fit, not an
  orthogonal DFT bin; it is exact for a tone at ``b`` but neighboring
  frequencies can leak.
"""

from __future__ import annotations

import numpy as np

from .data import DEFAULT_PERIOD, tone

__all__ = [
    "DEFAULT_PERIOD",
    "band_basis",
    "capacity_curve",
    "cv_probe",
    "delta_k",
    "khat",
    "pca_probe",
    "probe_score",
    "project",
    "retention",
    "ridge_fit_predict",
    "spectrum",
    "tone",
]

ALPHAS = np.logspace(-4, 3, 8)


def _as_1d(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError("x must be one-dimensional")
    if arr.size == 0:
        raise ValueError("x must be non-empty")
    return arr


def band_basis(n: int, b: float, k: int = DEFAULT_PERIOD) -> np.ndarray:
    """Cosine/sine basis for band ``b`` over ``n`` samples."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k <= 0:
        raise ValueError("k must be positive")
    if not np.isfinite(b):
        raise ValueError("b must be finite")
    t = np.arange(n)
    return np.column_stack(
        [np.cos(2 * np.pi * b * t / k), np.sin(2 * np.pi * b * t / k)]
    )


def project(x: np.ndarray, b: float, k: int = DEFAULT_PERIOD) -> complex:
    r"""Least-squares complex coefficient of ``x`` at band ``b``.

    Projects onto the exact ``cos/sin`` basis. The fit is exact for a tone at
    ``b`` and is the correct least-squares projection for fractional bands.
    """
    x = _as_1d(x)
    basis = band_basis(x.size, b, k)
    coef = np.linalg.lstsq(basis, x, rcond=None)[0]
    return complex(coef[0], -coef[1])


def _check_pair(y_hat: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_hat = _as_1d(y_hat)
    y = _as_1d(y)
    if y_hat.shape != y.shape:
        raise ValueError("y_hat and y must have the same shape")
    return y_hat, y


def _score_predictions(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[1] != 2:
        raise ValueError("truth and prediction must be (n, 2)")
    residual = float(np.sum((truth - prediction) ** 2))
    total = float(np.sum((truth - truth.mean(axis=0)) ** 2))
    true_complex = truth[:, 0] + 1j * truth[:, 1]
    pred_complex = prediction[:, 0] + 1j * prediction[:, 1]
    phase_error = np.angle(
        np.exp(1j * (np.angle(pred_complex) - np.angle(true_complex)))
    )
    amplitude = np.abs(pred_complex) / (np.abs(true_complex) + 1e-12)
    return {
        "r2": 1 - residual / (total + 1e-30),
        "phase_error_mean": float(np.mean(np.abs(phase_error))),
        "phase_error_median": float(np.median(np.abs(phase_error))),
        "amplitude_ratio_median": float(np.median(amplitude)),
        "dk_mean": float(np.mean(np.abs(pred_complex / (true_complex + 1e-30) - 1))),
    }


def _grouped_alpha(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas: np.ndarray
) -> float:
    """Select alpha by leave-one-group-out residuals on the training rows."""
    unique = np.unique(groups)
    if len(unique) < 2:
        raise ValueError("grouped alpha selection needs at least two groups")
    n, d = x.shape
    best = (np.inf, float(alphas[0]))
    for alpha in alphas:
        residual = np.empty_like(y)
        if d <= n:
            precision = x.T @ x + alpha * np.eye(d)
            solved = np.linalg.solve(precision, np.column_stack([x.T @ y, x.T]))
            fitted = x @ solved[:, : y.shape[1]]
            error = y - fitted
            for group in unique:
                test = groups == group
                xg = x[test]
                hat = xg @ solved[:, y.shape[1] :][:, test]
                residual[test] = np.linalg.solve(
                    np.eye(len(xg)) - hat + 1e-12 * np.eye(len(xg)), error[test]
                )
        else:
            kernel = x @ x.T
            hat = kernel @ np.linalg.inv(kernel + alpha * np.eye(n))
            error = y - hat @ y
            for group in unique:
                test = groups == group
                block = hat[np.ix_(test, test)]
                size = int(test.sum())
                residual[test] = np.linalg.solve(
                    np.eye(size) - block + 1e-12 * np.eye(size), error[test]
                )
        mse = float(np.mean(residual**2))
        if mse < best[0]:
            best = (mse, float(alpha))
    return best[1]


def ridge_fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alphas: np.ndarray | None = None,
    groups: np.ndarray | None = None,
) -> np.ndarray:
    """Ridge readout with train-only scaling and row- or group-wise alpha CV."""
    x_train = np.asarray(x_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    x_test = np.asarray(x_test, dtype=float)
    if x_train.ndim != 2 or y_train.ndim != 2 or x_test.ndim != 2:
        raise ValueError("x and y must be 2-D arrays")
    if len(x_train) != len(y_train) or x_train.shape[1] != x_test.shape[1]:
        raise ValueError("train/test shapes are inconsistent")
    if len(x_train) < 2:
        raise ValueError("at least two training rows are required")
    if alphas is None:
        alphas = ALPHAS

    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0) + 1e-8
    x_train = (x_train - mean) / scale
    x_test = (x_test - mean) / scale
    y_mean = y_train.mean(axis=0)
    y_train = y_train - y_mean

    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != (len(x_train),):
            raise ValueError("groups must have one value per training row")
        alpha = _grouped_alpha(x_train, y_train, groups, alphas)
    else:
        kernel = x_train @ x_train.T
        identity = np.eye(len(x_train))
        best = (np.inf, float(alphas[0]))
        for candidate in alphas:
            hat = kernel @ np.linalg.inv(kernel + candidate * identity)
            residual = (y_train - hat @ y_train) / (1 - np.diag(hat) + 1e-12)[:, None]
            mse = float(np.mean(residual**2))
            if mse < best[0]:
                best = (mse, float(candidate))
        alpha = best[1]

    n, d = x_train.shape
    if d <= n:
        weight = np.linalg.solve(
            x_train.T @ x_train + alpha * np.eye(d), x_train.T @ y_train
        )
    else:
        kernel = x_train @ x_train.T
        weight = x_train.T @ np.linalg.solve(kernel + alpha * np.eye(n), y_train)
    return x_test @ weight + y_mean


def probe_score(
    coordinates: np.ndarray,
    target: np.ndarray,
    test_indices: np.ndarray,
) -> dict[str, float]:
    """Leave-one-phase-out score for a low-dimensional readout."""
    coordinates = np.asarray(coordinates, dtype=float)
    target = np.asarray(target, dtype=float)
    test_indices = np.asarray(test_indices, dtype=int)
    if len(coordinates) != len(target):
        raise ValueError("coordinates and target must have the same length")
    prediction = np.zeros((len(test_indices), target.shape[1]))
    for row, index in enumerate(test_indices):
        train = np.arange(len(coordinates)) != index
        prediction[row] = ridge_fit_predict(
            coordinates[train],
            target[train],
            coordinates[index : index + 1],
        )[0]
    return _score_predictions(target[test_indices], prediction)


def pca_probe(
    h: np.ndarray,
    target: np.ndarray,
    k: int,
    test_indices: np.ndarray,
) -> dict[str, float]:
    """PCA-``k`` readout with the basis fit on each training fold."""
    h = np.asarray(h, dtype=float)
    target = np.asarray(target, dtype=float)
    test_indices = np.asarray(test_indices, dtype=int)
    if h.ndim != 2 or len(h) != len(target):
        raise ValueError("h and target must have the same number of rows")
    if k <= 0:
        raise ValueError("k must be positive")
    prediction = np.zeros((len(test_indices), target.shape[1]))
    for row, index in enumerate(test_indices):
        train = np.arange(len(h)) != index
        mean = h[train].mean(axis=0)
        _, _, vt = np.linalg.svd(h[train] - mean, full_matrices=False)
        basis = vt[:k]
        coordinates = (h - mean) @ basis.T
        prediction[row] = ridge_fit_predict(
            coordinates[train],
            target[train],
            coordinates[index : index + 1],
        )[0]
    return _score_predictions(target[test_indices], prediction)


def cv_probe(
    h: np.ndarray,
    target: np.ndarray,
    fold_groups: np.ndarray,
    *,
    kind: str = "linear",
    inner_groups: np.ndarray | None = None,
    pca_k: int | None = None,
) -> dict[str, float]:
    """Grouped held-out probe with all preprocessing fit on training folds.

    ``kind='quadratic'`` uses degree-2 features after train-fold PCA. If
    ``pca_k`` is omitted for that probe, the pre-registered capacity is 16.
    """
    h = np.asarray(h, dtype=float)
    target = np.asarray(target, dtype=float)
    fold_groups = np.asarray(fold_groups)
    if h.ndim != 2 or target.ndim != 2 or len(h) != len(target):
        raise ValueError("h and target must be matching 2-D arrays")
    if fold_groups.shape != (len(h),):
        raise ValueError("fold_groups must have one value per row")
    if kind not in {"linear", "quadratic", "mean"}:
        raise ValueError("kind must be linear, quadratic, or mean")
    if inner_groups is None:
        inner_groups = fold_groups
    inner_groups = np.asarray(inner_groups)
    if inner_groups.shape != (len(h),):
        raise ValueError("inner_groups must have one value per row")
    if kind == "quadratic" and pca_k is None:
        pca_k = 16
    if pca_k is not None and pca_k <= 0:
        raise ValueError("pca_k must be positive")

    prediction = np.zeros_like(target)
    for fold in np.unique(fold_groups):
        test = fold_groups == fold
        train = ~test
        if kind == "mean":
            prediction[test] = target[train].mean(axis=0)
            continue
        coordinates = h
        if pca_k is not None:
            mean = h[train].mean(axis=0)
            singular, vt = np.linalg.svd(h[train] - mean, full_matrices=False)[1:]
            rank = max(1, int(np.sum(singular > singular[0] * 1e-10)))
            basis = vt[: min(pca_k, rank, len(vt))]
            coordinates = (h - mean) @ basis.T
        if kind == "quadratic":
            rows, columns = np.triu_indices(coordinates.shape[1])
            quadratic = coordinates[:, :, None] * coordinates[:, None, :]
            coordinates = np.column_stack([coordinates, quadratic[:, rows, columns]])
        prediction[test] = ridge_fit_predict(
            coordinates[train],
            target[train],
            coordinates[test],
            groups=inner_groups[train],
        )
    return _score_predictions(target, prediction)


def capacity_curve(
    h: np.ndarray,
    target: np.ndarray,
    ks: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 16),
    test_indices: np.ndarray | None = None,
) -> dict[int, dict[str, float]]:
    """PCA capacity curve for a state matrix."""
    if test_indices is None:
        test_indices = np.arange(len(h))
    return {k: pca_probe(h, target, k, test_indices) for k in ks}


def retention(
    y_hat: np.ndarray, y: np.ndarray, b: float, k: int = DEFAULT_PERIOD
) -> float:
    r"""``r = |z(y_hat)|^2 / |z(y)|^2`` at band ``b`` (phase-blind)."""
    y_hat, y = _check_pair(y_hat, y)
    zy = project(y, b, k)
    if abs(zy) < 1e-15:
        raise ValueError("zero target coefficient; retention is undefined")
    return abs(project(y_hat, b, k)) ** 2 / abs(zy) ** 2


def khat(
    y_hat: np.ndarray, y: np.ndarray, b: float, k: int = DEFAULT_PERIOD
) -> complex:
    r"""``khat = z(y_hat) / z(y)`` -- phase-aligned complex amplitude ratio."""
    y_hat, y = _check_pair(y_hat, y)
    zy = project(y, b, k)
    if abs(zy) < 1e-15:
        raise ValueError("zero target coefficient; khat is undefined")
    return project(y_hat, b, k) / zy


def delta_k(
    y_hat: np.ndarray, y: np.ndarray, b: float, k: int = DEFAULT_PERIOD
) -> float:
    r"""``|khat - 1|`` -- relative error carrying the phase error (0 = perfect)."""
    return abs(khat(y_hat, y, b, k) - 1.0)


def spectrum(x: np.ndarray, b_grid: np.ndarray, k: int = DEFAULT_PERIOD) -> np.ndarray:
    r"""Power per frequency over a grid: ``S(b) = |z_b|^2 / 2``.

    A unit-power tone (amplitude ``sqrt(2)``) reads 1.0 at its own band.
    """
    grid = np.asarray(b_grid, dtype=float).reshape(-1)
    if grid.size == 0:
        raise ValueError("b_grid must be non-empty")
    return np.array([abs(project(x, b, k)) ** 2 / 2.0 for b in grid])
