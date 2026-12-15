"""Shared test data. Fixtures defined here are available in every test file."""

import numpy as np
import pytest


@pytest.fixture
def make_data():
    """Return a function that builds a small problem with a known answer.

    X (n genes x p features) and Y (n genes x m samples) are column centered, and
    Y = X A B + noise, where A is p x k, and B is k x m with orthonormal rows.
    Component j has weight `scales[j]`, so the singular values are well separated
    and the components are identifiable.
    """

    def _make(n=200, p=20, m=8, k=3, noise=0.0, seed=0, support=None, orthogonal=False):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, p))
        if orthogonal:  # X'X = n I: coordinate descent is then exact after one sweep
            X = np.linalg.qr(X - X.mean(0))[0] * np.sqrt(n)
        X = X - X.mean(0)

        scales = np.linspace(3.0, 1.0, k)
        A = np.zeros((p, k))
        for j in range(k):
            if support is None:
                A[:, j] = rng.normal(size=p)
            else:
                A[support[j], j] = rng.choice([-1.0, 1.0], size=len(support[j])) * 2.0
            A[:, j] *= scales[j]
        B = np.linalg.qr(rng.normal(size=(m, k)))[0].T  # k x m, orthonormal rows

        Y = X @ A @ B + noise * rng.normal(size=(n, m))
        Y = Y - Y.mean(0)
        return X, Y, A, B

    return _make
