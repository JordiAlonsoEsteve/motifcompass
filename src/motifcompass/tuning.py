"""Choose the hyperparameters of the sparse RDA by cross-validation, with Optuna."""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from motifcompass.model import SparseRDA, Table, _check_inputs

__all__ = ["SparseRDA_CV"]

_REFIT_ITER_FACTOR = 10  # the final model gets more iterations ...
_REFIT_TOL_FACTOR = 10  # ... and a stricter tolerance than the models tried in the search


def _range(
    name: str, value: Any, low: float, high: float, integer: bool = False
) -> tuple[float, float]:
    """Check that ``value`` is a (min, max) pair with low <= min <= max <= high."""
    try:
        first, second = tuple(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a (min, max) pair, got {value!r}.") from None
    if integer and not all(isinstance(v, (int, np.integer)) for v in (first, second)):
        raise ValueError(f"{name} must be a pair of whole numbers, got {value!r}.")
    if not low <= first <= second <= high:
        raise ValueError(f"{name} must satisfy {low} <= min <= max <= {high}, got {value!r}.")
    return first, second


def _held_out_r2(truth: np.ndarray, predicted: np.ndarray) -> float:
    """1 - residual sum of squares / total sum of squares, both around 0 (Y is centered)."""
    # assert that the truth is centered column centered
    assert np.allclose(truth.mean(axis=0), 0, atol=1e-8), "truth must be centered"
    return float(1.0 - ((truth - predicted) ** 2).sum() / (truth**2).sum())


class SparseRDA_CV(BaseEstimator):
    """Sparse RDA whose hyperparameters are chosen by cross-validation (Optuna).

    Each trial draws ``n_components``, ``alpha`` and ``l1_ratio`` from the ranges you give,
    fits :class:`~motifcompass.SparseRDA` on the training genes of every fold and scores it by
    the R squared of its predictions for the held-out genes. The settings with the best mean
    score are then refitted on all genes.

    Nothing is learned from the held-out genes: in every fold the columns of X are centered
    (and scaled, see ``standardize_x``) and the columns of Y centered using the training
    genes only. The final model uses the means (and scales) of all genes. ``fit`` therefore
    takes X and Y as they are; do not center them yourself.

    Parameters
    ----------
    alpha : (float, float)
        Range of the penalty strength, searched on a log scale. Both values above 0.
        There is no default: a sensible range depends on the scale of your data.
    n_components : (int, int), default (2, 10)
        Range of the number of components. The smallest value is at least 2, and the largest
        is lowered to the number of features of X or the number of samples of Y if one of
        them is smaller (with a warning).
    l1_ratio : (float, float), default (0.2, 1.0)
        Range of the share of the L1 (sparsity) penalty, between 0 and 1.
    n_trials : int, default 30
        Total number of settings to try. With ``storage_dir``, trials finished in an earlier
        run count, so a second run with a larger number only adds the difference.
    n_splits : int, default 5
        Folds of the cross-validation (genes are split at random).
    random_state : int, default 0
        Seed of the fold split and of Optuna's sampler: the same data and settings give the
        same search.
    max_iter, tol : int, float
        Iteration limit and tolerance of the models tried. The final model gets 10 times the
        iterations and a tolerance 10 times smaller.
    standardize_x : bool, default False
        Scale every column of X to unit variance (after centering), so that features with
        a large range, such as k-mer counts next to motif scores, are not favoured by the
        penalty. With False, X is only centered.
    storage_dir : str or path, optional
        Folder for the search, saved as ``<storage_dir>/<study_name>.db``. Stop and continue
        later, or add trials, by running again with the same settings and data. Without it,
        the search lives in memory and nothing is written.
    study_name : str, default "motifcompass"
        Name of the saved search.
    progress : bool, default True
        Show a progress bar over the trials.

    Attributes
    ----------
    best_params_ : dict
        ``n_components``, ``alpha`` and ``l1_ratio`` of the best trial.
    best_score_ : float
        Mean held-out R squared of the best trial.
    best_estimator_ : SparseRDA
        The best settings fitted on all genes, with X centered and scaled as described above.
        Its ``A`` and ``B`` are the result.
    study_ : optuna.Study
        All trials; ``study_.trials_dataframe()`` lists them.
    x_scaler_ : StandardScaler
        Centers (and scales) X, learned from all genes. Apply it before
        ``best_estimator_.predict``, or use :meth:`predict`.
    y_mean_ : ndarray
        The column means of Y, subtracted before fitting.
    """

    def __init__(
        self,
        alpha: tuple[float, float],
        n_components: tuple[int, int] = (2, 10),
        l1_ratio: tuple[float, float] = (0.2, 1.0),
        n_trials: int = 30,
        n_splits: int = 5,
        random_state: int = 0,
        max_iter: int = 1000,
        tol: float = 1e-6,
        standardize_x: bool = False,
        storage_dir: str | Path | None = None,
        study_name: str = "motifcompass",
        progress: bool = True,
    ):
        self.alpha = alpha
        self.n_components = n_components
        self.l1_ratio = l1_ratio
        self.n_trials = n_trials
        self.n_splits = n_splits
        self.random_state = random_state
        self.max_iter = max_iter
        self.tol = tol
        self.standardize_x = standardize_x
        self.storage_dir = storage_dir
        self.study_name = study_name
        self.progress = progress

    # ------------------------------------------------------------------ checks
    def _check_params(self, n_features: int, n_samples: int, n_genes: int) -> dict:
        """Validate the settings against the data; returns the ranges to search."""
        alpha = _range("alpha", self.alpha, np.finfo(float).tiny, np.inf)
        l1_ratio = _range("l1_ratio", self.l1_ratio, 0.0, 1.0)
        n_components = _range("n_components", self.n_components, 2, np.inf, integer=True)
        n_trials = self.n_trials
        if isinstance(n_trials, bool) or not isinstance(n_trials, (int, np.integer)):
            raise TypeError(f"n_trials must be a whole number, got {n_trials!r}.")
        if n_trials < 0:
            raise ValueError(f"n_trials must be 0 or more, got {n_trials}.")
        if not isinstance(self.n_splits, (int, np.integer)) or not 2 <= self.n_splits <= n_genes:
            raise ValueError(
                f"n_splits must be a whole number from 2 to the number of genes ({n_genes}), "
                f"got {self.n_splits!r}."
            )
        if not self.study_name or any(c in self.study_name for c in "/\\"):
            raise ValueError(f"study_name must be a plain name, got {self.study_name!r}.")

        most = min(n_features, n_samples)
        if n_components[0] > most:
            raise ValueError(
                f"n_components starts at {n_components[0]}, but at most {most} components are "
                f"possible: X has {n_features} features and Y has {n_samples} samples."
            )
        if n_components[1] > most:
            warnings.warn(
                f"n_components goes up to {n_components[1]} but at most {most} are possible "
                f"(X has {n_features} features, Y has {n_samples} samples); searching up to "
                f"{most}.",
                UserWarning,
                stacklevel=3,
            )
            n_components = (n_components[0], most)
        return {"alpha": alpha, "l1_ratio": l1_ratio, "n_components": n_components}

    def _make_scaler(self) -> StandardScaler:
        return StandardScaler(with_std=self.standardize_x)

    # --------------------------------------------------------------------- fit
    def fit(self, X: Table, Y: Table) -> SparseRDA_CV:
        """Search for the best settings and fit the best model on all genes.

        X is genes x features, Y is genes x samples, as they are: not centered. With
        DataFrames the genes must be the same in both, in the same order.
        """
        X_arr, Y_arr, (genes, features, samples) = _check_inputs(X, Y)
        ranges = self._check_params(X_arr.shape[1], Y_arr.shape[1], X_arr.shape[0])
        folds = list(
            KFold(self.n_splits, shuffle=True, random_state=self.random_state).split(X_arr)
        )

        def score(params: dict) -> float:
            """Mean held-out R squared of one setting; centering and scaling use training genes."""
            scores = []
            for train, test in folds:
                scaler = self._make_scaler().fit(X_arr[train])
                y_mean = Y_arr[train].mean(axis=0, keepdims=True)
                held_out = Y_arr[test] - y_mean
                with warnings.catch_warnings():  # not converged / empty components: judged by R2
                    warnings.simplefilter("ignore")
                    model = SparseRDA(**params).fit(
                        scaler.transform(X_arr[train]),
                        Y_arr[train] - y_mean,
                        max_iter=self.max_iter,
                        tol=self.tol,
                    )
                scores.append(_held_out_r2(held_out, model.predict(scaler.transform(X_arr[test]))))
            return float(np.mean(scores))

        def objective(trial: optuna.Trial) -> float:
            return score(
                {
                    "n_components": trial.suggest_int("n_components", *ranges["n_components"]),
                    "alpha": trial.suggest_float("alpha", *ranges["alpha"], log=True),
                    "l1_ratio": trial.suggest_float("l1_ratio", *ranges["l1_ratio"]),
                }
            )

        self.study_ = self._run_search(objective, X_arr, Y_arr, ranges)

        # final model: all genes, centered and scaled with their own means
        self.x_scaler_ = self._make_scaler().fit(X_arr)
        self.y_mean_ = Y_arr.mean(axis=0)
        X_final, Y_final = self.x_scaler_.transform(X_arr), Y_arr - self.y_mean_
        if genes is not None:  # hand the names on, so the final model knows them
            X_final = pd.DataFrame(X_final, index=genes, columns=features)
            Y_final = pd.DataFrame(Y_final, index=genes, columns=samples)

        self.best_params_ = dict(self.study_.best_params)
        self.best_score_ = float(self.study_.best_value)
        self.best_estimator_ = SparseRDA(**self.best_params_).fit(
            X_final,
            Y_final,
            max_iter=self.max_iter * _REFIT_ITER_FACTOR,
            tol=self.tol / _REFIT_TOL_FACTOR,
        )
        return self

    def _run_search(self, objective, X: np.ndarray, Y: np.ndarray, ranges: dict) -> optuna.Study:
        """Create (or reopen) the study and run the trials still missing."""
        complete = (optuna.trial.TrialState.COMPLETE,)
        if self.storage_dir is None:
            file_storage = None
        else:
            folder = Path(self.storage_dir).expanduser().resolve()
            folder.mkdir(parents=True, exist_ok=True)
            file_storage = optuna.storages.RDBStorage(f"sqlite:///{folder / self.study_name}.db")

        verbosity = optuna.logging.get_verbosity()
        optuna.logging.set_verbosity(optuna.logging.WARNING)  # one bar, not a line per trial
        try:
            study = optuna.create_study(
                study_name=self.study_name,
                storage=file_storage,
                sampler=optuna.samplers.TPESampler(seed=self.random_state),
                direction="maximize",
                load_if_exists=True,
            )
            self._check_same_search(study, X, Y, ranges)
            done = len(study.get_trials(deepcopy=False, states=complete))
            if self.n_trials - done > 0:
                study.optimize(
                    objective, n_trials=self.n_trials - done, show_progress_bar=self.progress
                )
            if file_storage is not None:
                # keep a copy in memory, and let go of the file (an open connection lingers)
                memory = optuna.storages.InMemoryStorage()
                optuna.copy_study(
                    from_study_name=self.study_name, from_storage=file_storage, to_storage=memory
                )
                study = optuna.load_study(study_name=self.study_name, storage=memory)
        finally:
            optuna.logging.set_verbosity(verbosity)
            if file_storage is not None:
                file_storage.engine.dispose()
        if not study.get_trials(deepcopy=False, states=complete):
            raise ValueError("No trial has finished: use n_trials of 1 or more.")
        return study

    def _check_same_search(self, study: optuna.Study, X: np.ndarray, Y: np.ndarray, ranges: dict):
        """Stop a saved search from being continued with other data or other settings."""
        digest = hashlib.sha256()
        for table in (X, Y):
            digest.update(np.ascontiguousarray(table, dtype=float).tobytes())
        now = {
            "data": digest.hexdigest(),
            "shape": [*X.shape, Y.shape[1]],
            "ranges": {name: [float(v) for v in pair] for name, pair in ranges.items()},
            "n_splits": int(self.n_splits),
            "random_state": self.random_state,
            "standardize_x": bool(self.standardize_x),
        }
        before = study.user_attrs.get("search")
        if before is None and not study.trials:
            study.set_user_attr("search", now)
            return
        if before is None:
            raise ValueError(
                f"The saved search {self.study_name!r} was not made by SparseRDACV, so it "
                "cannot be checked against these data. Use another study_name."
            )
        changed = [name for name in now if now[name] != before.get(name)]
        if changed:
            raise ValueError(
                f"The saved search {self.study_name!r} was made with other "
                f"{', '.join(changed)}. Use another study_name, or another storage_dir, "
                "to start a new search."
            )

    # ----------------------------------------------------------------- predict
    def predict(self, X: Table) -> np.ndarray | pd.DataFrame:
        """Predicted Y (genes x samples) for new genes, on the scale of the Y given to fit.

        X is genes x features as the features were given to ``fit``: not centered or scaled.
        A DataFrame in gives a DataFrame out.
        """
        if not hasattr(self, "best_estimator_"):
            raise NotFittedError("Call fit first.")
        scaled = self.x_scaler_.transform(np.asarray(X, dtype=float))
        if isinstance(X, pd.DataFrame):
            scaled = pd.DataFrame(scaled, index=X.index, columns=X.columns)
        predicted = self.best_estimator_.predict(scaled) + self.y_mean_
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(
                predicted, index=X.index, columns=self.best_estimator_.sample_names_
            )
        return predicted
