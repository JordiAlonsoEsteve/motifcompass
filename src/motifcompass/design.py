import contextlib
import io
import re
import warnings

import numpy as np
import pandas as pd
from patsy import dmatrix
from patsy.contrasts import ContrastMatrix


class WeightedSum:
    """Sum-to-zero under the observed counts: sum_i n_i * alpha_i = 0.
    Last level is the dependent one; its row is -n[:-1]/n[-1]."""

    def __init__(self, counts):
        self.n = np.asarray(counts, float)

    def code_with_intercept(self, levels):
        return ContrastMatrix(np.eye(len(levels)), [f"[{l}]" for l in levels])

    def code_without_intercept(self, levels):
        k = len(levels)
        M = np.vstack([np.eye(k - 1), -self.n[:-1] / self.n[-1]])
        return ContrastMatrix(M, [f"[{l}]" for l in levels[:-1]])


def check_proportional(df, factors, atol=1e-9):
    levels = [list(df[f].cat.categories) for f in factors]
    idx = pd.MultiIndex.from_product(levels, names=factors)
    n = (
        df.groupby(factors, observed=True)
        .size()
        .reindex(idx, fill_value=0)
        .to_numpy(float)
        .reshape([len(l) for l in levels])
    )
    margins = [n.sum(axis=tuple(j for j in range(n.ndim) if j != i)) for i in range(n.ndim)]
    expected = margins[0]
    for m in margins[1:]:
        expected = np.multiply.outer(expected, m)
    expected = expected / n.sum() ** (n.ndim - 1)
    if not ((n > 0).all() and np.allclose(n, expected, atol=atol)):
        print(df.groupby(factors, observed=True).size().unstack(fill_value=0))
        raise AssertionError("not balanced/proportional (counts above)")
    return "balanced" if n.min() == n.max() else "proportional"


def check_orthogonal_terms(dm, tol=1e-9):
    X = np.asarray(dm)
    G = X.T @ X
    sl = dm.design_info.term_slices
    terms = list(sl)
    for i, t in enumerate(terms):
        for u in terms[i + 1 :]:
            assert np.abs(G[sl[t], sl[u]]).max() < tol, f"{t.name()} not orthogonal to {u.name()}"


def trim_to_proportional(meta, row, col, seed=0):
    """Subsample every cell of each `row` level down to that level's minimum cell
    count over `col`, so that n_ij = n_i (proportional)."""
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in meta.groupby(row):
        k = g.groupby(col).size().min()
        for _, h in g.groupby(col):
            keep += list(rng.choice(h.index, k, replace=False))
    return meta.loc[meta.index.isin(keep)]  # preserves original order


def weighted_sum_design(meta, factors, interactions=True, check=True):
    """meta: DataFrame (index = sample names) with one column per factor.
    Returns a DataFrame design matrix (same index) with weighted sum-to-zero coding."""
    m = meta[factors].copy()
    for f in factors:  # categorical, fixed level order
        m[f] = pd.Categorical(m[f], categories=sorted(m[f].unique()))
    if check:
        print("design:", check_proportional(m, factors))
    env = {}
    for f in factors:
        env[f] = m[f]
        env[f"ws_{f}"] = WeightedSum(
            m[f].value_counts(sort=False).reindex(m[f].cat.categories).values
        )
    sep = " * " if interactions else " + "
    formula = sep.join(f"C({f}, ws_{f})" for f in factors)
    dm = dmatrix(formula, env, return_type="dataframe")
    dm.index = meta.index
    if check:
        check_orthogonal_terms(dm)
    return dm


def _orth_basis(X, tol=1e-10, scale=None):
    """Orthonormal basis of col(X); rank-revealing, so collinear columns are fine.
    Singular values below tol * scale are dropped; scale defaults to the largest one,
    but pass the *original* scale when X is a residual that may be pure rounding noise."""
    X = np.asarray(X, float)
    if X.shape[1] == 0:
        return np.zeros((X.shape[0], 0))
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    ref = s[0] if scale is None else scale
    return U[:, s > tol * ref] if ref > 0 else U[:, :0]


def _clean_name(name):
    """'C(a, ws_a):C(b, ws_b)' -> 'a:b'."""
    return re.sub(r"C\(\s*([^,()]+?)\s*(?:,[^()]*)?\)", r"\1", name)


def _find_term(slices, term):
    clean = {_clean_name(n): n for n in slices}
    if term in slices:
        return term
    if term in clean:
        return clean[term]
    raise KeyError(f"term {term!r} not in design; available: {sorted(clean)}")


def project_into_row_space_of_block(
    Y,
    design,
    term=None,
    partial=True,
    adjust=None,
    full=False,
    return_residual=True,
    verbose=False,
):
    """Project Y (genes x samples) onto one term of a design: an (optionally partial) RDA.

    Parameters
    ----------
    Y : DataFrame, genes x samples (columns = sample names).
    design : DataFrame from patsy (samples x columns, e.g. `weighted_sum_design(...)`),
        aligned to Y.columns by its index. With `term=None` it is instead taken to be the
        raw block of columns to project onto (the old behaviour; no conditioning).
    term : which term to project onto: a factor name ("treatment"), an interaction
        ("treatment:time"), or patsy's full term name. Names are matched after dropping
        the C(..., coding) wrapper.
    partial : True  -> condition on all the other terms (and the intercept), like vegan's
                       rda(Y ~ term + Condition(others)): the others are removed from Y
                       *and* from the term's columns (Frisch-Waugh-Lovell), so the result
                       is the term's effect adjusted for the others, in balanced or
                       unbalanced designs alike.
              False -> plain projection of Y onto the term's columns, no conditioning.
    adjust : with partial=True, only condition on these terms (default: all the others;
        the intercept is always included).
    full : True -> effect in sample space (genes x samples); False -> coordinates in an
        orthonormal basis of the term (genes x rank).
    return_residual : also return what is left of the (conditioned) Y after removing the
        effect, i.e. the residuals of the full model when partial=True and adjust=None.
    verbose : print the effect's share of the total variance of Y.

    Returns
    -------
    effect, or (effect, residual) if return_residual.
    """
    Yv = Y.to_numpy(float)
    X_cond = None
    if term is None:
        X_block = np.asarray(design, float)
    else:
        info = design.design_info
        sl = {t.name(): s for t, s in info.term_slices.items()}
        pos = design.index.get_indexer(Y.columns)
        if (pos < 0).any() or len(design) != Y.shape[1]:
            raise ValueError("design.index must hold exactly the sample names in Y.columns")
        X = design.to_numpy(float)[pos]
        cols = np.arange(X.shape[1])
        key = _find_term(sl, term)
        X_block = X[:, cols[sl[key]]]
        if partial:
            drop = {key}
            if adjust is not None:
                keep = {_find_term(sl, a) for a in adjust} | {"Intercept"}
                drop |= set(sl) - keep
            idx = [i for n, s in sl.items() if n not in drop for i in cols[s]]
            X_cond = X[:, idx]

    scale = np.linalg.norm(X_block, 2) if X_block.size else 0.0  # before conditioning
    if X_cond is not None and X_cond.shape[1]:
        Qo = _orth_basis(X_cond)
        Yv_w = Yv - (Yv @ Qo) @ Qo.T  # others removed from the outcome ...
        X_block = X_block - Qo @ (Qo.T @ X_block)  # ... and from the term itself
    else:
        Yv_w = Yv

    Qk = _orth_basis(X_block, scale=scale)
    if Qk.shape[1] == 0:
        warnings.warn("term has no variation left after conditioning; effect is zero")
    coords = Yv_w @ Qk
    effect = coords @ Qk.T

    if verbose:
        total = ((Yv - Yv.mean(axis=1, keepdims=True)) ** 2).sum()
        print("share of total variance in this block:", (effect**2).sum() / total)

    if full:
        eff = pd.DataFrame(effect, index=Y.index, columns=Y.columns)
    else:
        eff = pd.DataFrame(
            coords,
            index=Y.index,
            columns=[f"{term or 'block'}_{i+1}" for i in range(coords.shape[1])],
        )
    if return_residual:
        return eff, pd.DataFrame(Yv_w - effect, index=Y.index, columns=Y.columns)
    return eff


def _is_proportional(meta, factors):
    if len(factors) == 1:  # a single factor is always "proportional"
        return True
    m = meta[factors].copy()
    for f in factors:
        m[f] = pd.Categorical(m[f], categories=sorted(m[f].unique()))
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # check_proportional prints on failure
            check_proportional(m, factors)
        return True
    except AssertionError:
        return False


def select_terms(
    Y,
    meta,
    terms,
    model=None,
    model_interactions=True,
    coding="auto",
    add_mean=False,
    partial=False,
):
    """Keep exactly the terms you ask for. Returns `(fit, residuals)`, both genes x samples.

    `fit` is what the selected terms explain; `residuals` are the residuals of the full model
    (all factors and their interactions), the same whichever terms you select.

    With the default `partial=False`, `fit` is the projection of Y on the selected terms alone,
    i.e. the group averages: selecting "treatment" gives every sample of a treatment the same
    values, the treatment mean minus the grand mean, however many samples each time point has.
    With `partial=True`, each selected term is instead adjusted for everything else in the
    model (Type III style, as in a partial RDA). In a balanced or proportional design the two are
    identical; in an unbalanced one the adjusted effect is no longer the same for all the
    samples of a group, because it also depends on how the other factors are distributed.

        select_terms(Y, meta, "time")                          # time only
        select_terms(Y, meta, ["treatment", "treatment:time"]) # treatment and its interaction
        select_terms(Y, meta, ["time", "treatment:time"])      # time and its interaction

    Parameters
    ----------
    meta : DataFrame, index = sample names (the columns of Y), one column per factor.
    terms : a term or list of terms: a factor ("time") or an interaction ("treatment:time",
        the order of the factors does not matter).
    model : factors to fit together (default: every column of `meta`).
    model_interactions : fit the interactions between the model factors (default True).
    coding : "auto" uses `weighted_sum_design` coding for balanced/proportional designs and
        plain sum-to-zero coding otherwise; or force "weighted" / "sum".
    add_mean : add each gene's grand mean (its mean over samples) to `fit`. Default False:
        `fit` has mean 0 per gene, like `residuals`.
    partial : False (default): group averages of the selected terms, see above; True: each
        selected term adjusted for the others (`Y = mean + fit + (the rest) + residuals`).
    """
    terms = [terms] if isinstance(terms, str) else list(terms)
    model = list(meta.columns) if model is None else list(model)
    missing = [x for x in Y.columns if x not in meta.index]
    if missing:
        raise ValueError(f"samples in Y.columns missing from meta.index: {missing[:5]}")
    meta = meta.loc[Y.columns]

    if coding == "auto":
        coding = "weighted" if _is_proportional(meta, model) else "sum"
    if coding == "weighted":
        dm = weighted_sum_design(meta, model, model_interactions, check=False)
    elif coding == "sum":
        sep = " * " if model_interactions else " + "
        dm = dmatrix(sep.join(f"C({f}, Sum)" for f in model), meta[model], return_type="dataframe")
    else:
        raise ValueError("coding must be 'auto', 'weighted' or 'sum'")

    sl = {t.name(): s for t, s in dm.design_info.term_slices.items()}
    by_factors = {frozenset(_clean_name(k).split(":")): k for k in sl if k != "Intercept"}
    available = sorted(_clean_name(k) for k in by_factors.values())
    if not terms:
        raise ValueError(f"no terms selected; available: {available}")
    chosen = set()
    for t in terms:
        key = by_factors.get(frozenset(t.split(":")))
        if key is None:
            raise KeyError(f"term {t!r} not in the model; available: {available}")
        chosen.add(key)

    X = dm.to_numpy(float)
    cols = np.arange(X.shape[1])
    Qf = _orth_basis(X)
    Yv = Y.to_numpy(float)
    full_fit = (Yv @ Qf) @ Qf.T
    if partial:
        rest = np.concatenate([cols[s] for n, s in sl.items() if n not in chosen])
        Qr = _orth_basis(X[:, rest])
        fit = full_fit - (Yv @ Qr) @ Qr.T  # what the selected terms add to the rest
    else:
        own = np.concatenate([cols[sl["Intercept"]]] + [cols[sl[n]] for n in sl if n in chosen])
        Qs, Q1 = _orth_basis(X[:, own]), _orth_basis(X[:, cols[sl["Intercept"]]])
        fit = (Yv @ Qs) @ Qs.T - (Yv @ Q1) @ Q1.T  # selected terms alone, minus the mean
    resid = Yv - full_fit
    if add_mean:
        fit = fit + Yv.mean(axis=1, keepdims=True)
    mk = lambda A: pd.DataFrame(A, index=Y.index, columns=Y.columns)
    return mk(fit), mk(resid)
