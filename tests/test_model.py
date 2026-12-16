"""Tests of the model: does it solve the problem it claims to solve?"""

import numpy as np
import pandas as pd
import pytest

from motifcompass.model import SparseRDA, _canonicalize

# sklearn warns whenever alpha=0 ("use LinearRegression instead"); we test that case on purpose
no_penalty = pytest.mark.filterwarnings("ignore:With alpha=0")


# ------------------------------------------------------------------------------- helpers
# The model stores only A, B and a few diagnostics, so the quantities below are computed here.


def r_squared(model, X, Y):
    return 1 - ((Y - model.predict(X)) ** 2).sum() / (Y**2).sum()  # Y is column centered


def sparsity(model):
    """Fraction of the weights in A that are exactly zero."""
    return float(np.mean(model.A_ == 0))


def selected_features(model):
    """Features with a non-zero weight in at least one component."""
    return np.flatnonzero(np.any(model.A_ != 0, axis=1))


def objective_path(model):
    """The objective after each iteration (the model stores a leading inf as a placeholder)."""
    path = np.asarray(model.obj_values_)
    return path[np.isfinite(path)]


def classical_rda_fit(X, Y, k):
    """Reference solution without penalty: rank-k truncated SVD of Y projected onto span(X)."""
    PY = X @ np.linalg.pinv(X) @ Y
    U, s, Vt = np.linalg.svd(PY, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k], Vt[:k]  # fitted values, row space of the components


# ----------------------------------------------------------------------------- alpha = 0


@no_penalty
def test_no_penalty_recovers_an_exact_planted_solution(make_data):
    X, Y, _, B_true = make_data(noise=0.0, orthogonal=True)
    model = SparseRDA(n_components=3, alpha=0.0).fit(X, Y)

    np.testing.assert_allclose(model.predict(X), Y, atol=1e-8)
    assert r_squared(model, X, Y) == pytest.approx(1.0)
    # the components are only defined up to rotation, so compare the subspace they span
    np.testing.assert_allclose(model.B_.T @ model.B_, B_true.T @ B_true, atol=1e-8)


@no_penalty
def test_no_penalty_matches_classical_rda_on_noisy_data(make_data):
    X, Y, _, _ = make_data(noise=0.5, seed=1, orthogonal=True)
    fitted, row_space = classical_rda_fit(X, Y, k=3)
    model = SparseRDA(n_components=3, alpha=0.0).fit(X, Y)

    np.testing.assert_allclose(model.predict(X), fitted, atol=1e-7)
    np.testing.assert_allclose(model.B_.T @ model.B_, row_space.T @ row_space, atol=1e-7)


@no_penalty
def test_no_penalty_matches_classical_rda_with_correlated_features(make_data):
    # The realistic case: a tolerance that allows for the inner solver's own precision.
    X, Y, _, _ = make_data(noise=0.5, seed=2)
    fitted, _ = classical_rda_fit(X, Y, k=3)
    model = SparseRDA(n_components=3, alpha=0.0).fit(X, Y)

    relative_error = np.linalg.norm(model.predict(X) - fitted) / np.linalg.norm(fitted)
    assert relative_error < 1e-4


# ----------------------------------------------------------------------------- alpha > 0


@pytest.mark.parametrize("alpha", [0.01, 0.1, 0.5])
@pytest.mark.parametrize("l1_ratio", [0.2, 0.5, 1.0])
def test_objective_never_increases(make_data, alpha, l1_ratio):
    """Alternating minimisation: each step can only lower the objective.

    The allowance is the precision of the inner solver (its tol), not a free parameter:
    each A-step is solved to that precision, and the B-step is exact.
    """
    X, Y, _, _ = make_data(noise=0.5, seed=3)
    model = SparseRDA(n_components=3, alpha=alpha, l1_ratio=l1_ratio).fit(X, Y)

    objective = objective_path(model)
    assert len(objective) > 2, "too easy: it should need a few iterations"
    assert sparsity(model) < 1, "all components were shrunk to zero: the test says nothing"
    assert np.all(np.diff(objective) <= 1e-8 * objective[0])


@pytest.mark.filterwarnings("ignore:Some components have all zero")  # at the top alpha
def test_more_penalty_gives_a_sparser_solution(make_data):
    X, Y, _, _ = make_data(noise=0.5, seed=4)
    values = [
        sparsity(SparseRDA(n_components=2, alpha=alpha).fit(X, Y))
        for alpha in (0.01, 0.5, 2, 5, 8)  # the planted weights are large, so this takes a lot
    ]
    assert values == sorted(values)
    assert values[0] < 0.1 and values[-1] > 0.7


def test_sparse_model_finds_the_planted_features(make_data):
    support = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    X, Y, _, _ = make_data(n=500, noise=0.3, seed=5, support=support)
    model = SparseRDA(n_components=3, alpha=0.2).fit(X, Y)

    chosen = set(selected_features(model))
    planted = {feature for group in support for feature in group}
    assert planted <= chosen, f"missed features {planted - chosen}"
    assert len(chosen - planted) <= 2, f"too many false positives {chosen - planted}"


def test_all_zero_components_raise_a_warning(make_data):
    X, Y, _, _ = make_data(noise=0.5)
    with pytest.warns(UserWarning, match="all zero loadings"):
        model = SparseRDA(n_components=2, alpha=1e3).fit(X, Y)
    assert sparsity(model) == 1.0
    assert len(selected_features(model)) == 0


# ----------------------------------------------------------------------------- invariants


def test_loadings_are_orthonormal_and_in_canonical_form(make_data):
    X, Y, _, _ = make_data(noise=0.5, seed=6)
    model = SparseRDA(n_components=3, alpha=0.05).fit(X, Y)

    np.testing.assert_allclose(model.B_ @ model.B_.T, np.eye(3), atol=1e-10)
    assert np.all(np.diff(model.variance_explained_) <= 0), "components must be sorted"
    for column in model.A_.values.T:  # the largest entry of every component is positive
        assert column[np.abs(column).argmax()] > 0


def test_canonicalize_sorts_components_and_fixes_signs_without_changing_the_fit(make_data):
    # A fit rarely returns components out of order (the warm start sorts them), so test the
    # function directly: scramble a known solution, then check that it is put back in order.
    X, Y, A, B = make_data(noise=0.1, seed=12)  # strongest component first
    A_bad, B_bad = A[:, ::-1].copy(), B[::-1].copy()  # weakest first
    A_bad[:, 0] *= -1  # a sign flip that must be applied to A and B together
    B_bad[0] *= -1

    A_new, B_new, variance = _canonicalize(A_bad.copy(), B_bad.copy(), X, Y)

    np.testing.assert_allclose(X @ A_new @ B_new, X @ A @ B)  # same model, different bookkeeping
    assert np.all(np.diff(variance) < 0), "components must be sorted, strongest first"
    for column in A_new.T:
        assert column[np.abs(column).argmax()] > 0


def test_prediction_is_consistent_with_the_weights(make_data):
    X, Y, _, _ = make_data(noise=0.5, seed=7)
    model = SparseRDA(n_components=3, alpha=0.05).fit(X, Y)

    np.testing.assert_allclose(model.predict(X), X @ (model.A_ @ model.B_))
    assert 0 < r_squared(model, X, Y) < 1


def test_order_of_the_genes_does_not_matter(make_data):
    X, Y, _, _ = make_data(noise=0.5, seed=8)
    order = np.random.default_rng(0).permutation(len(X))
    first = SparseRDA(n_components=3, alpha=0.05).fit(X, Y)
    shuffled = SparseRDA(n_components=3, alpha=0.05).fit(X[order], Y[order])

    np.testing.assert_allclose(first.A_, shuffled.A_, atol=1e-6)
    np.testing.assert_allclose(first.B_, shuffled.B_, atol=1e-6)


def test_fitting_twice_gives_identical_results(make_data):
    X, Y, _, _ = make_data(noise=0.5, seed=9)
    first = SparseRDA(n_components=3, alpha=0.05).fit(X, Y)
    second = SparseRDA(n_components=3, alpha=0.05).fit(X, Y)

    assert np.array_equal(first.A_, second.A_)
    assert np.array_equal(first.B_, second.B_)


def test_generalises_to_genes_the_model_has_not_seen(make_data):
    X, Y, _, _ = make_data(n=400, noise=0.5, seed=10)
    # The model has no intercept: centre with the TRAINING means, for the held-out genes too.
    X_mean, Y_mean = X[:300].mean(0), Y[:300].mean(0)
    X_train, Y_train = X[:300] - X_mean, Y[:300] - Y_mean
    X_test, Y_test = X[300:] - X_mean, Y[300:] - Y_mean

    model = SparseRDA(n_components=3, alpha=0.05).fit(X_train, Y_train)
    assert r_squared(model, X_test, Y_test) > 0.8


# ----------------------------------------------------------------------------- pandas input


def frames(X, Y):
    genes = [f"gene{i}" for i in range(len(X))]
    return (
        pd.DataFrame(X, genes, [f"kmer{j}" for j in range(X.shape[1])]),
        pd.DataFrame(Y, genes, [f"sample{j}" for j in range(Y.shape[1])]),
    )


def test_dataframes_give_the_same_fit_and_keep_the_names(make_data):
    X, Y, _, _ = make_data(noise=0.5, seed=11)
    X_df, Y_df = frames(X, Y)
    from_arrays = SparseRDA(n_components=3, alpha=0.05).fit(X, Y)
    from_frames = SparseRDA(n_components=3, alpha=0.05).fit(X_df, Y_df)

    assert np.allclose(from_arrays.A_, from_frames.A_.values, atol=1e-6)
    assert from_arrays.feature_names_in_ is None
    assert list(from_frames.feature_names_in_[:2]) == ["kmer0", "kmer1"]
    assert list(from_frames.sample_names_[:2]) == ["sample0", "sample1"]
    assert list(from_frames.gene_names_[:2]) == ["gene0", "gene1"]


def test_genes_in_a_different_order_are_refused(make_data):
    X, Y, _, _ = make_data()
    X_df, Y_df = frames(X, Y)
    with pytest.raises(ValueError, match="different order"):
        SparseRDA(n_components=2).fit(X_df, Y_df.iloc[::-1])


def test_different_genes_are_refused(make_data):
    X, Y, _, _ = make_data()
    X_df, Y_df = frames(X, Y)
    with pytest.raises(ValueError, match="different genes"):
        SparseRDA(n_components=2).fit(X_df, Y_df.iloc[5:])


def test_predict_refuses_reordered_columns(make_data):
    X, Y, _, _ = make_data(noise=0.5)
    X_df, Y_df = frames(X, Y)
    model = SparseRDA(n_components=2, alpha=0.05).fit(X_df, Y_df)
    with pytest.raises(ValueError, match="columns of X differ"):
        model.predict(X_df[X_df.columns[::-1]])
