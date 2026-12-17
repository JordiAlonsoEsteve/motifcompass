import numpy as np
import pandas as pd
import pytest
from patsy import dmatrix

from motifcompass.design import _orth_basis, project_into_row_space_of_block, weighted_sum_design
from motifcompass.design import select_terms as _select_terms


def select_terms(*a, **kw):
    """The older tests are about the adjusted (partial) effects."""
    kw.setdefault("partial", True)
    return _select_terms(*a, **kw)


BAL = {(a, b): 4 for a in "ab" for b in range(3)}
UNB = {("a", 0): 9, ("a", 1): 4, ("a", 2): 6, ("b", 0): 3, ("b", 1): 10, ("b", 2): 5}
PROP = {("a", 0): 2, ("a", 1): 4, ("a", 2): 6, ("b", 0): 3, ("b", 1): 6, ("b", 2): 9}


def P(X):
    Q = _orth_basis(X)
    return Q @ Q.T


ALL = ["treatment", "time", "treatment:time"]


def make(counts, seed=0):
    rows = [k for k, v in counts.items() for _ in range(v)]
    meta = pd.DataFrame(rows, columns=["treatment", "time"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    rng = np.random.default_rng(seed)
    Y = pd.DataFrame(rng.normal(size=(30, len(meta))) + 3, columns=meta.index)
    Y += np.outer(rng.normal(size=30), (meta.treatment == "a").astype(float))
    Y += np.outer(rng.normal(size=30), (meta.time == 1).astype(float))
    Y += np.outer(rng.normal(size=30), (meta.time == 2).astype(float))
    return Y, meta


def design_like_auto(meta, counts):
    if counts is UNB:
        return dmatrix("C(treatment, Sum) * C(time, Sum)", meta, return_type="dataframe")
    return weighted_sum_design(meta, ["treatment", "time"], check=False)


def term_factors(patsy_name):
    """'C(treatment, Sum):C(time, Sum)' or '...ws_...' -> frozenset({'treatment', 'time'})"""
    import re

    return frozenset(re.findall(r"C\((\w+),", patsy_name))


def split_cols(dm, chosen):
    """(full design, columns of every term that was not chosen, intercept included)."""
    X = dm.to_numpy(float)
    sl = {t.name(): s for t, s in dm.design_info.term_slices.items()}
    sel = [n for n in sl if n != "Intercept" and term_factors(n) in chosen]
    assert len(sel) == len(chosen)
    return X, np.hstack([X[:, s] for n, s in sl.items() if n not in sel])


SELECTIONS = [
    ["time"],
    ["treatment"],
    ["treatment:time"],
    ["treatment", "treatment:time"],
    ["time", "treatment:time"],
    ["time", "treatment"],
    ALL,
]


def fs(sel):
    return {frozenset(t.split(":")) for t in sel}


@pytest.mark.parametrize("counts", [BAL, UNB, PROP])
@pytest.mark.parametrize("sel", SELECTIONS, ids=lambda s: "+".join(s))
def test_fit_is_unique_contribution_of_selected_terms(counts, sel):
    Y, meta = make(counts)
    fit, res = select_terms(Y, meta, sel)
    X, rest = split_cols(design_like_auto(meta, counts), fs(sel))
    I = np.eye(len(X))
    np.testing.assert_allclose(fit.values, Y.values @ (P(X) - P(rest)), atol=1e-9)
    np.testing.assert_allclose(res.values, Y.values @ (I - P(X)), atol=1e-9)
    # decomposition: Y = (model without the selection) + selection + residuals
    np.testing.assert_allclose((Y.values @ P(rest)) + fit.values + res.values, Y.values, atol=1e-9)
    assert np.abs(fit.mean(axis=1)).max() < 1e-9 and np.abs(res.mean(axis=1)).max() < 1e-9
    assert np.abs(fit.values @ rest).max() < 1e-9  # nothing the other terms explain
    assert np.abs(res.values @ X).max() < 1e-9


@pytest.mark.parametrize("counts", [BAL, UNB, PROP])
@pytest.mark.parametrize("t", ["treatment", "time", "treatment:time"])
def test_single_term_matches_project_into_row_space_of_block(counts, t):
    Y, meta = make(counts)
    dm = design_like_auto(meta, counts)
    eff, res = project_into_row_space_of_block(
        Y, dm, t, partial=True, full=True, return_residual=True
    )
    fit, res2 = select_terms(Y, meta, t)
    np.testing.assert_allclose(fit.values, eff.values, atol=1e-9)
    np.testing.assert_allclose(res2.values, res.values, atol=1e-9)


def test_select_everything_reconstructs_Y_with_mean():
    for counts in (BAL, UNB, PROP):
        Y, meta = make(counts)
        fit, res = select_terms(Y, meta, ALL)
        np.testing.assert_allclose(
            Y.mean(axis=1).values[:, None] + fit.values + res.values, Y.values, atol=1e-9
        )


def test_add_mean():
    Y, meta = make(UNB)
    fit, res = select_terms(Y, meta, "time")
    fit_m, res_m = select_terms(Y, meta, "time", add_mean=True)
    np.testing.assert_allclose(fit_m.values, fit.values + Y.mean(axis=1).values[:, None], atol=1e-9)
    np.testing.assert_allclose(res_m.values, res.values)
    assert (fit_m.mean(axis=1) - Y.mean(axis=1)).abs().max() < 1e-9


def test_interaction_name_order_and_str_vs_list():
    Y, meta = make(UNB)
    a, _ = select_terms(Y, meta, "treatment:time")
    b, _ = select_terms(Y, meta, ["time:treatment"])
    c, _ = select_terms(Y, meta, ["time:treatment", "time:treatment"])  # duplicates are fine
    np.testing.assert_allclose(a.values, b.values)
    np.testing.assert_allclose(a.values, c.values)
    d, _ = select_terms(Y, meta, ["time", "treatment"])
    e, _ = select_terms(Y, meta, ("treatment", "time"))
    np.testing.assert_allclose(d.values, e.values)


def test_always_a_tuple_and_labels():
    Y, meta = make(UNB)
    out = select_terms(Y, meta, "time")
    assert isinstance(out, tuple) and len(out) == 2
    for d in out:
        assert (
            isinstance(d, pd.DataFrame) and d.index.equals(Y.index) and d.columns.equals(Y.columns)
        )


def test_model_argument_and_extra_meta_columns_and_order():
    Y, meta = make(UNB)
    m2 = meta.copy()
    m2["junk"] = "x"
    a, ra = select_terms(Y, m2.sample(frac=1, random_state=1), "time", model=["treatment", "time"])
    b, rb = select_terms(Y, meta, "time")
    np.testing.assert_allclose(a.values, b.values, atol=1e-9)
    np.testing.assert_allclose(ra.values, rb.values, atol=1e-9)
    # single-factor model: just that factor's group means (minus the grand mean)
    f, _r = select_terms(Y, meta, "time", model=["time"])
    D = dmatrix("C(time, Sum)", meta, return_type="dataframe").to_numpy(float)
    np.testing.assert_allclose(f.values, Y.values @ (P(D) - P(np.ones((len(meta), 1)))), atol=1e-9)
    # without interactions in the model, the interaction can't be selected
    with pytest.raises(KeyError):
        select_terms(Y, meta, "treatment:time", model_interactions=False)


def test_errors():
    Y, meta = make(UNB)
    with pytest.raises(KeyError, match="available"):
        select_terms(Y, meta, "nope")
    with pytest.raises(KeyError):
        select_terms(Y, meta, "Intercept")
    with pytest.raises(ValueError, match="no terms"):
        select_terms(Y, meta, [])
    with pytest.raises(ValueError, match="missing"):
        select_terms(Y, meta.iloc[:-2], "time")
    with pytest.raises(ValueError):
        select_terms(Y, meta, "time", coding="x")


@pytest.mark.parametrize("coding", ["auto", "sum", "weighted"])
def test_codings_run_and_balanced_codings_agree(coding):
    Y, meta = make(BAL)
    f, _r = select_terms(Y, meta, ["time", "treatment:time"], coding=coding)
    g, _ = select_terms(Y, meta, ["time", "treatment:time"], coding="sum")
    np.testing.assert_allclose(f.values, g.values, atol=1e-9)


def test_no_noise_and_inputs_unchanged(capsys):
    Y, meta = make(UNB)
    Y0, m0 = Y.copy(), meta.copy()
    select_terms(Y, meta, "time")
    assert capsys.readouterr().out == ""
    pd.testing.assert_frame_equal(Y, Y0)
    pd.testing.assert_frame_equal(meta, m0)


# ------------------------------------------------------------------ partial=False (the default)
@pytest.mark.parametrize("counts", [BAL, UNB, PROP])
@pytest.mark.parametrize("sel", SELECTIONS, ids=lambda s: "+".join(s))
def test_default_is_the_selected_terms_alone(counts, sel):
    Y, meta = make(counts)
    fit, res = _select_terms(Y, meta, sel)  # default: partial=False
    X, _rest = split_cols(design_like_auto(meta, counts), fs(sel))
    sl = {t.name(): s for t, s in design_like_auto(meta, counts).design_info.term_slices.items()}
    own = np.hstack(
        [X[:, sl["Intercept"]]]
        + [X[:, s] for n, s in sl.items() if n != "Intercept" and term_factors(n) in fs(sel)]
    )
    ones = X[:, sl["Intercept"]]
    np.testing.assert_allclose(fit.values, Y.values @ (P(own) - P(ones)), atol=1e-9)
    np.testing.assert_allclose(
        res.values, Y.values @ (np.eye(len(X)) - P(X)), atol=1e-9
    )  # same residuals
    np.testing.assert_allclose(
        res.values, _select_terms(Y, meta, sel, partial=True)[1].values, atol=1e-9
    )
    assert np.abs(fit.mean(axis=1)).max() < 1e-9


@pytest.mark.parametrize("counts", [BAL, UNB, PROP])
def test_one_value_per_treatment_however_unbalanced(counts):
    """Samples of the same treatment get exactly the same fit: the treatment mean - grand mean."""
    Y, meta = make(counts)
    fit, _ = _select_terms(Y, meta, "treatment")
    for cols in meta.groupby("treatment").groups.values():
        np.testing.assert_allclose(
            fit[cols].values, np.repeat(fit[cols].values[:, :1], len(cols), axis=1), atol=1e-12
        )
        np.testing.assert_allclose(
            fit[cols[0]].values, Y[cols].mean(axis=1).values - Y.mean(axis=1).values, atol=1e-9
        )


def test_partial_true_varies_within_a_group_when_unbalanced_and_default_does_not():
    Y, meta = make(UNB)
    adj, _ = _select_terms(Y, meta, "treatment", partial=True)
    own, _ = _select_terms(Y, meta, "treatment")
    cols = meta.index[meta.treatment == "a"]
    assert adj[cols].T.std().max() > 1e-3
    assert own[cols].T.std().max() < 1e-12


def test_near_balanced_design_like_the_PTI_data():
    """13 treatments x 6 times, 4 samples per cell, a few cells with only 3."""
    rng = np.random.default_rng(0)
    rows = []
    for ti, trt in enumerate(f"t{i}" for i in range(13)):
        for tm in range(6):
            n = 3 if (ti * 6 + tm) % 7 == 0 and ti < 10 else 4
            rows += [(trt, tm)] * n
    meta = pd.DataFrame(rows, columns=["treatment", "time"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    Y = pd.DataFrame(rng.normal(size=(50, len(meta))), columns=meta.index)
    own, _ = _select_terms(Y, meta, "treatment")
    adj, _ = _select_terms(Y, meta, "treatment", partial=True)
    spread = lambda F: F.T.groupby(meta.treatment.values).std().max(axis=1)
    assert spread(own).max() < 1e-12  # exactly one value per treatment
    assert spread(adj).max() > 1e-2  # the adjusted effect is not


@pytest.mark.parametrize("counts", [BAL, PROP])
def test_both_modes_agree_when_the_design_is_orthogonal(counts):
    Y, meta = make(counts)
    for sel in SELECTIONS:
        a, _ = _select_terms(Y, meta, sel)
        b, _ = _select_terms(Y, meta, sel, partial=True)
        np.testing.assert_allclose(a.values, b.values, atol=1e-9)


def test_selecting_everything_agrees_in_any_design():
    Y, meta = make(UNB)
    a, _ = _select_terms(Y, meta, ALL)
    b, _ = _select_terms(Y, meta, ALL, partial=True)
    np.testing.assert_allclose(a.values, b.values, atol=1e-9)


def test_interaction_selection_default_is_constant_within_cells():
    Y, meta = make(UNB)
    fit, _ = _select_terms(Y, meta, ["treatment", "treatment:time"])
    for cols in meta.groupby(["treatment", "time"]).groups.values():
        np.testing.assert_allclose(
            fit[cols].values, np.repeat(fit[cols].values[:, :1], len(cols), axis=1), atol=1e-12
        )


def test_add_mean_with_default_mode():
    Y, meta = make(UNB)
    a, _ = _select_terms(Y, meta, "time")
    b, _ = _select_terms(Y, meta, "time", add_mean=True)
    np.testing.assert_allclose(b.values, a.values + Y.mean(axis=1).values[:, None], atol=1e-9)
