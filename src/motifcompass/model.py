"""Sparse Redundancy analysis (sRDA). Pure maths: no files, no plotting.

Y (genes x samples) is regressed on X (genes x motifs), and the fitted values
are summarised with a singular value decomposition.
Optionally (depending on hyperparameters) with sparse refinement.
"""

import warnings
from typing import TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import linear_model

Array: TypeAlias = npt.NDArray[np.float64]
Table: TypeAlias = pd.DataFrame | np.ndarray  # genes in rows; a DataFrame also carries the names
Names: TypeAlias = np.ndarray | None  # None when the input was a plain array


def _objective_function(Y, X, A, B, alpha, l1_ratio):
    """
    1/(2n) ||Y - X A B||_F^2 + alpha * l1_ratio * ||A||_1
    + 0.5 * alpha * (1 - l1_ratio) * ||A||_F^2
    """
    n = Y.shape[0]
    reconstruction = X @ A @ B
    fit = np.linalg.norm(Y - reconstruction, "fro") ** 2 / (2 * n)
    l1_norm = alpha * l1_ratio * np.sum(np.abs(A))
    l2_norm = 0.5 * alpha * (1 - l1_ratio) * np.sum(A**2)
    return fit + l1_norm + l2_norm


def _lasso(dependent_matrix, independent_matrix, gram_matrix, alpha, l1_ratio, tol):
    """Estimate A using scikit-learn's native multi-target ElasticNet."""
    model = linear_model.ElasticNet(
        alpha=alpha,
        l1_ratio=l1_ratio,
        fit_intercept=False,
        precompute=gram_matrix,
        max_iter=5000,
        tol=tol,
    )
    model.fit(independent_matrix, dependent_matrix)
    return model.coef_.T  # Shape: (n_kmers, n_components)


def _procustres(Y, X, A):
    """
    Solve for B using Procrustes analysis.
    """
    G = Y.T @ X @ A
    U, _, Vt = np.linalg.svd(G, full_matrices=False)
    B = (U @ Vt).T
    return B


def _r2_score(Y, X, A, B):
    Y_pred = X @ A @ B
    ss_res = np.sum((Y - Y_pred) ** 2)
    ss_tot = np.sum((Y - np.mean(Y, axis=0)) ** 2)
    return 1 - (ss_res / ss_tot)


def _rda_warm_start(Y, X, n_components):
    U, s, _ = np.linalg.svd(X, full_matrices=False)

    keep = s > 1e-5 * s[0]
    # "ridge" regularized regression to avoid numerical problems if rank deficient
    U = U[:, keep]
    s = s[keep]

    # Projection onto the retained column space
    P = U @ U.T
    PY = P @ Y

    # Right singular vectors of the projection
    _, _, Vty = np.linalg.svd(PY, full_matrices=False)
    B = Vty[:n_components, :]
    # B is enough to start the iterative procedure
    # components x samples
    return B


def _variance_explained(A, B, X, Y) -> list:
    Z = X @ A
    tss = (Y**2).sum()  # assumes Y is column centered, which is a requirement for the model
    pct_comp = []
    for i in range(A.shape[1]):
        fitted_values = np.outer(Z[:, i], B[i,])
        rss = ((Y - fitted_values) ** 2).sum()
        pct_comp.append(100 * (tss - rss) / tss)

    return pct_comp


def _canonicalize(A, B, X, Y):
    """
    Canonicalize the solution by sorting components by variance explained and
    ensuring that the largest absolute value in each column of A is positive.
    """
    var_explained = _variance_explained(A, B, X, Y)
    sorted_indices = np.argsort(var_explained)[::-1]
    A = A[:, sorted_indices]
    B = B[sorted_indices, :]
    var_explained = [var_explained[i] for i in sorted_indices]

    # Ensure that the largest absolute value in each column of A is positive
    for i in range(A.shape[1]):
        if np.abs(A[:, i]).max() == 0:
            continue
        if A[:, i][np.abs(A[:, i]).argmax()] < 0:
            A[:, i] *= -1
            B[i, :] *= -1

    return A, B, var_explained


def _solve(Y, X, n_components, alpha, l1_ratio, max_iter, tol, verbose) -> tuple:
    """
    Solve the sparse RDA problem using an alternating optimization approach.
    """
    obj_values = [np.inf]  # Initialize with infinity for convergence check

    # Warm start for B
    if verbose:
        print("Starting warm start for B...")
    B = _rda_warm_start(Y, X, n_components)
    if alpha > 0:
        # Precompute Gram matrix for lasso
        gram_matrix = X.T @ X
        for iteration in range(max_iter):
            # A given B
            # assert that the n_comp is smaller than the number of features!!
            assert (
                B.shape[0] <= B.shape[1]
            ), "Number of components must be less than or equal to the number of features"
            A = _lasso(Y @ B.T, X, gram_matrix, alpha, l1_ratio, tol)
            # B given A
            B = _procustres(Y, X, A)

            # Check convergence
            obj_values.append(_objective_function(Y, X, A, B, alpha, l1_ratio))
            if verbose:
                print(f"Iteration {iteration + 1}, Objective Value: {obj_values[-1]:.4f}")

            if iteration > 0 and abs(obj_values[-1] - obj_values[-2]) < tol:
                if verbose:
                    print(
                        f"Converged after {iteration + 1} iterations. \n"
                        f"Sparsity of A: {np.sum(A == 0) / A.size:.2%} \n"
                        f"R^2: {_r2_score(Y, X, A, B):.4f}"
                    )
                break
        # we finished iterations without convergence, but we still want to return the solution
        # Let's print a warning
        if iteration == max_iter - 1 and abs(obj_values[-1] - obj_values[-2]) >= tol:
            warnings.warn(
                f"Maximum iterations ({max_iter}) reached without convergence. "
                f"Final objective value: {obj_values[-1]:.4f}, "
                f"Change in objective: {abs(obj_values[-1] - obj_values[-2]):.10f}.",
                UserWarning,
                stacklevel=2,
            )

    else:
        A = np.linalg.pinv(X) @ Y @ B.T

    # canonicalization of A and B
    A, B, var_explained = _canonicalize(A, B, X, Y)
    # is any column in A is all 0, raise a warning
    if np.any(np.all(A == 0, axis=0)):
        warnings.warn(
            "Some components have all zero loadings in A. "
            "Reduce the number of components or decrease sparsity penalty.",
            UserWarning,
            stacklevel=2,
        )
    return A, B, var_explained, obj_values


def _check_inputs(X: Table, Y: Table) -> tuple[Array, Array, tuple[Names, Names, Names]]:
    """Turn X and Y into float arrays and note their names.

    If both are DataFrames they must list the same genes in the same order. This is the only
    protection against a silent row mismatch, which gives plausible but wrong results.
    A DataFrame combined with a plain array cannot be checked.
    """
    if isinstance(X, pd.DataFrame) and isinstance(Y, pd.DataFrame) and not X.index.equals(Y.index):
        only_x, only_y = X.index.difference(Y.index), Y.index.difference(X.index)
        if len(only_x) or len(only_y):
            raise ValueError(
                f"X and Y list different genes: {len(only_x)} only in X {list(only_x[:3])}, "
                f"{len(only_y)} only in Y {list(only_y[:3])}. Keep the genes they share first "
                "(for example with match_genes)."
            )
        raise ValueError(
            "X and Y list the same genes in a different order. Reorder with Y = Y.loc[X.index]."
        )

    gene_names = next((np.asarray(t.index) for t in (X, Y) if isinstance(t, pd.DataFrame)), None)
    feature_names = np.asarray(X.columns) if isinstance(X, pd.DataFrame) else None
    sample_names = np.asarray(Y.columns) if isinstance(Y, pd.DataFrame) else None

    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X (genes x features) and Y (genes x samples) must be 2-dimensional.")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(
            f"X has {X.shape[0]} rows but Y has {Y.shape[0]}: both need one row per gene."
        )
    return X, Y, (gene_names, feature_names, sample_names)


class SparseRDA:
    def __init__(self, n_components=2, alpha=1.0, l1_ratio=0.5):
        self.n_components = n_components
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.is_fitted_ = False

    def fit(
        self,
        X: Table,
        Y: Table,
        max_iter=1000,
        tol=1e-6,
        verbose=False,
    ) -> "SparseRDA":
        """X: genes x features. Y: genes x samples, with each column centered.

        With DataFrames, the names are kept in `gene_names_`, `feature_names_in_` and
        `sample_names_` (None for plain arrays), and the row names of X and Y must match.
        """
        X, Y, names = _check_inputs(X, Y)

        # center X and Y
        # assert is np.array, so we can do inplace operations
        assert isinstance(X, np.ndarray) and isinstance(Y, np.ndarray)
        X = X - X.mean(axis=0)
        Y = Y - Y.mean(axis=0)

        self.gene_names_, self.feature_names_in_, self.sample_names_ = names
        assert self.n_components >= 2, "n_components must be at least 2"
        assert self.n_components <= min(
            X.shape[1], Y.shape[1]
        ), "n_components must be less than or equal to min(n_features_X, n_features_Y)"

        # assert Y is column centered,
        assert np.allclose(Y.mean(axis=0), 0), "Y must be column centered"

        self.A_, self.B_, self.variance_explained_, self.obj_values_ = _solve(
            Y,
            X,
            n_components=self.n_components,
            alpha=self.alpha,
            l1_ratio=self.l1_ratio,
            max_iter=max_iter,
            tol=tol,
            verbose=verbose,
        )
        self.is_fitted_ = True

        self.coef_ = self.A_ @ self.B_
        # features x samples, the effect of each feature on each sample

        # construct DataFrames for A and B if the input was a DataFrame
        if self.feature_names_in_ is not None:
            self.A_ = pd.DataFrame(self.A_, index=self.feature_names_in_)
        else:
            self.A_ = pd.DataFrame(self.A_)
        if self.sample_names_ is not None:
            self.B_ = pd.DataFrame(self.B_, columns=self.sample_names_)
        else:
            self.B_ = pd.DataFrame(self.B_)

        return self

    def predict(self, X: Table) -> Array:
        """
        Returns the predicted values of Y given X.
        This is, XAB.
        The returned matrix has shape (n_genes, n_samples), like Y.

        This is returned without any centering or scaling,
        bear that in mind if you want to compare it to the original Y.
        """
        assert self.is_fitted_, "Model must be fitted before calling predict"

        if (
            isinstance(X, pd.DataFrame)
            and self.feature_names_in_ is not None
            and not np.array_equal(np.asarray(X.columns), self.feature_names_in_)
        ):
            raise ValueError(
                "The columns of X differ from those the model was fitted on (names or order)."
            )
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.A_.shape[0]:
            raise ValueError(f"X must have {self.A_.shape[0]} columns, got shape {X.shape}.")
        return X @ self.A_.values @ self.B_.values
