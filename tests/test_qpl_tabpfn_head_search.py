"""QPL's TabPFN head: list-valued settings are searched, scalars stay fixed.

Why this exists. The standalone TabPFN arm searches ``balance_probabilities`` and, on
the Region A benchmark, chose ``True`` on every split of every dataset whose minority
class is under 30%. QPL's TabPFN head was fitted bare at ``False``, and on those
datasets it lost ~0.14 balanced accuracy to raw TabPFN with almost the same AUC -- a
threshold artefact, not a property of the quantum features. A list in the head's
settings block now means candidates, chosen on ``HEAD_CV`` folds with the same scoring
as every other head.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.model_selection import GridSearchCV

from qbiocode.learning.compute_qpl import (
    HEAD_CV,
    _resolve_head_args,
    _split_tabpfn_settings,
    build_head,
    compute_qpl,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


class TestSplittingTheSettingsBlock:
    def test_scalars_are_fixed_and_lists_are_candidates(self):
        fixed, searched = _split_tabpfn_settings(
            {"n_estimators": 4, "balance_probabilities": [True, False]})
        assert fixed == {"n_estimators": 4}
        assert searched == {"balance_probabilities": [True, False]}

    def test_a_one_value_list_is_that_value_with_no_search(self):
        fixed, searched = _split_tabpfn_settings({"balance_probabilities": [True]})
        assert fixed == {"balance_probabilities": True} and searched == {}

    def test_the_shipped_scalar_block_is_unchanged(self):
        block = {"model_version": "v2", "n_estimators": 2}
        assert _split_tabpfn_settings(block) == (block, {})

    @pytest.mark.parametrize("block, match", [
        ({"softmax_temperature": {"low": 0.5, "high": 1.0}}, "is a range"),
        ({"balance_probabilities": []}, "empty list"),
        ({"model_version": ["v2", "v2.5"]}, "selects the checkpoint"),
    ])
    def test_malformed_blocks_are_refused(self, block, match):
        with pytest.raises(ValueError, match=match):
            _split_tabpfn_settings(block)

    def test_refused_before_any_projection_is_paid_for(self):
        """_resolve_head_args runs before the projection; a bad TabPFN block must fail
        there, as a bad grid for any other head does."""
        with pytest.raises(ValueError, match="is a range"):
            _resolve_head_args({"tabpfn": {"n_estimators": {"low": 1, "high": 8}}},
                               ["tabpfn"])


class TestTheSearchedHead:
    def test_a_list_builds_a_grid_search_over_just_that_key(self, tabpfn_ready):
        head = build_head("tabpfn", 42, scoring="balanced_accuracy",
                          search_args={"n_estimators": 2,
                                       "balance_probabilities": [True, False]})
        assert isinstance(head, GridSearchCV)
        assert head.param_grid == {"balance_probabilities": [True, False]}
        assert head.cv == HEAD_CV and head.scoring == "balanced_accuracy"
        # The fixed setting and the seed reach the estimator the search wraps.
        inner = head.estimator.get_params()
        assert inner["n_estimators"] == 2 and inner["random_state"] == 42

    def test_scalars_alone_still_give_the_bare_head(self, tabpfn_ready):
        assert not isinstance(build_head("tabpfn", 42, search_args={"n_estimators": 2}),
                              GridSearchCV)

    def test_the_row_reports_the_full_winning_settings_and_the_head_metric(
            self, tmp_path, tabpfn_ready):
        rng = np.random.default_rng(0)
        X = rng.uniform(0, 1, (30, 2))
        y = np.array([i % 2 for i in range(30)])
        args = dict(backend="simulator", seed=42, q_seed=42, shots=100, resil_level=1,
                    average="weighted", multi_class="raise", grid_search=False,
                    cross_validation=2, qpl_projection_dir=str(tmp_path))
        frame = compute_qpl(
            X[:24], X[24:], y[:24], y[24:], args, data_key="t", encoding="Z",
            entanglement="linear", reps=1, classical_models=["tabpfn"],
            classical_models_args={"tabpfn": {"n_estimators": 1,
                                              "balance_probabilities": [True, False]}},
            head_scoring="balanced_accuracy",
        )
        cell = next(v for v in frame["results_qpl_tabpfn"] if isinstance(v, dict))
        params = cell["Model_Parameters"]
        best = params["best_params"]
        # Full settings, like every bare TabPFN row before it, with the chosen value.
        assert best["balance_probabilities"] in (True, False)
        assert "model_path" in best and best["n_estimators"] == 1
        assert params["head_scoring"] == "balanced_accuracy"
        assert params["head_search_args"]["balance_probabilities"] == [True, False]


class TestAGatedCheckpoint:
    """A searched TabPFN head must degrade as the bare head does when its weights are gated.

    compute_qpl skips a head whose fit raises TabPFN's licence/gated-repo error, after the
    projection is paid for and without losing the other heads. It recognises the error by
    its type name, so a GridSearchCV that turned it into "All the N fits failed" took the
    whole run down. No real checkpoint is needed: the estimator raises an error of that
    name from fit, as model loading does.
    """

    def test_the_searched_head_is_skipped_and_the_others_survive(self, tmp_path,
                                                                  monkeypatch):
        import importlib

        from sklearn.base import BaseEstimator, ClassifierMixin

        # The module, not the function qbiocode.learning re-exports under its name.
        qpl = importlib.import_module("qbiocode.learning.compute_qpl")

        class TabPFNLicenseError(RuntimeError):
            """Named as TabPFN's own, which is all compute_qpl checks."""

        class GatedTabPFN(BaseEstimator, ClassifierMixin):
            def __init__(self, balance_probabilities=False):
                self.balance_probabilities = balance_probabilities

            def fit(self, X, y):
                raise TabPFNLicenseError("the TabPFN licence has not been accepted")

        monkeypatch.setattr(qpl, "tabpfn_is_available", lambda: True)
        monkeypatch.setattr(qpl, "create_tabpfn_model",
                            lambda seed, **settings: GatedTabPFN(**settings))
        rng = np.random.default_rng(0)
        X = rng.uniform(0, 1, (30, 2))
        y = np.array([i % 2 for i in range(30)])
        args = dict(backend="simulator", seed=42, q_seed=42, shots=100, resil_level=1,
                    average="weighted", multi_class="raise", grid_search=False,
                    cross_validation=2, qpl_projection_dir=str(tmp_path))
        with pytest.warns(UserWarning, match="qpl_tabpfn could not run and was skipped"):
            frame = compute_qpl(
                X[:24], X[24:], y[:24], y[24:], args, data_key="g", encoding="Z",
                entanglement="linear", reps=1, classical_models=["lr", "tabpfn"],
                classical_models_args={"tabpfn": {"balance_probabilities": [True, False]}},
            )
        assert sorted(c for c in frame.columns if c.startswith("results_")) == [
            "results_qpl_lr"]
