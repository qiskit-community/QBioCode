"""The trial budget buys distinct configurations (``_tuning._optimize_distinct``).

TPE draws its start-up trials at random, with replacement, from a seeded stream. On a
space of lists that wasted budget two ways, both measured on the benchmark's own trial
logs: a space no larger than the budget had its budget cut to its size and was then
sampled with replacement (the Fourier control's 8 bandwidths: 5 ever tried, in every one
of 2,520 cells; L1 nb's 8 smoothing values: 5), and a larger one re-fitted configurations
it had already scored (about 4 of 30 trials per cell for QPL, PQK and TabPFN).
"""

import time

import numpy as np
import optuna
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

from qbiocode.evaluation.model_evaluation import extract_binary_scores, modeleval
from qbiocode.evaluation.protocol import ValidationSplit
from qbiocode.learning import _tuning
from qbiocode.learning._tuning import build_search_space, run_function_study, run_study

#: The Fourier control's bandwidths, and the default its trial 0 is.
BANDWIDTHS = [0.0491, 0.0982, 0.1963, 0.3927, 0.7854, 1.0, 1.5708, 3.1416]
#: QPL's d24 search: 3 x 5 x 3 x 8 = 360 points, every dimension a list.
QPL_SPACE = {
    "encoding": ["Z", "ZZ", "P"],
    "reps": [1, 2, 3, 4, 6],
    "entanglement": ["linear", "pairwise", "circular"],
    "bandwidth": BANDWIDTHS,
}
QPL_DEFAULT = {"encoding": "ZZ", "reps": 4, "entanglement": "pairwise", "bandwidth": 1.0}


@pytest.fixture(scope="module")
def toy():
    rng = np.random.RandomState(0)
    X = rng.randn(60, 3)
    y = (X[:, 0] + 0.8 * rng.randn(60) > 0).astype(int)
    fit, val = np.arange(36), np.arange(36, 48)
    split = ValidationSplit(X[fit], X[val], y[fit], y[val], fit_idx=fit, val_idx=val)
    return {"X": X[:48], "y": y[:48], "split": split}


def _recording_compute(calls, fail_on=None):
    """A quantum-shaped compute function that records every configuration it is given.

    Its score depends on the configuration (through C), so the search has something to
    steer on; ``fail_on`` names a configuration that raises.
    """

    def compute(X_train, X_test, y_train, y_test, args, model="fake", **params):
        calls.append(dict(params))
        if fail_on is not None and all(params.get(k) == v for k, v in fail_on.items()):
            raise RuntimeError("unbuildable corner")
        C = 0.01 + params.get("bandwidth", 1.0) * (1 + params.get("reps", 1))
        estimator = LogisticRegression(C=C).fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        return modeleval(y_test, y_pred, time.time(), dict(params), args, model=model,
                         verbose=False, y_score=extract_binary_scores(estimator, X_test))

    return compute


def _function_study(toy, space, default, n_trials, calls, fail_on=None, seed=42):
    return run_function_study(
        _recording_compute(calls, fail_on), build_search_space("fake", space),
        toy["X"], toy["y"], {"seed": seed}, model="fake", n_trials=n_trials, seed=seed,
        validation=toy["split"], default_params=default,
    )


def _keys(configs):
    return [tuple(sorted(c.items())) for c in configs]


class TestASpaceNoLargerThanTheBudgetIsSearchedExhaustively:
    def test_the_fourier_bandwidths_are_all_tried_once(self, toy):
        calls = []
        tuned = _function_study(toy, {"bandwidth": BANDWIDTHS}, {"bandwidth": 1.0}, 30, calls)
        assert sorted(c["bandwidth"] for c in calls) == sorted(BANDWIDTHS)
        assert tuned.n_trials == len(BANDWIDTHS) == len(tuned.trials)
        # Trial 0 is still the default; the rest follow in config order.
        assert tuned.trials[0].is_default and tuned.trials[0].params == {"bandwidth": 1.0}
        assert [t.params["bandwidth"] for t in tuned.trials[1:]] == [
            b for b in BANDWIDTHS if b != 1.0]

    def test_a_two_dimensional_grid_is_covered(self, toy):
        calls = []
        space = {"bandwidth": BANDWIDTHS[:4], "reps": [1, 2, 3]}
        _function_study(toy, space, {"bandwidth": 0.0491, "reps": 1}, 12, calls)
        assert len(calls) == 12 and len(set(_keys(calls))) == 12

    def test_a_default_outside_the_choices_is_one_more_point(self, toy):
        calls = []
        _function_study(toy, {"bandwidth": [0.1, 0.2]}, {"bandwidth": 1.0}, 30, calls)
        assert sorted(c["bandwidth"] for c in calls) == [0.1, 0.2, 1.0]

    def test_nb_smoothing_through_the_classical_cv_path(self, toy):
        seen = []

        class CountingNB(GaussianNB):
            def fit(self, X, y, **kwargs):
                seen.append(self.var_smoothing)
                return super().fit(X, y, **kwargs)

        grid = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
        space = build_search_space("nb", {"var_smoothing": grid})
        tuned = run_study(CountingNB, space, toy["X"], toy["y"], cv=3, n_trials=30, seed=42,
                          default_params={"var_smoothing": 1e-9})
        assert sorted(set(seen)) == grid and len(seen) == 3 * len(grid)   # 3 CV folds each
        assert tuned.n_trials == len(grid)

    def test_nb_smoothing_through_the_validation_path(self, toy):
        seen = []

        class CountingNB(GaussianNB):
            def fit(self, X, y, **kwargs):
                seen.append(self.var_smoothing)
                return super().fit(X, y, **kwargs)

        grid = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
        space = build_search_space("nb", {"var_smoothing": grid})
        tuned = run_study(CountingNB, space, toy["X"], toy["y"], cv=None, n_trials=30,
                          seed=42, validation=toy["split"],
                          default_params={"var_smoothing": 1e-9})
        assert sorted(seen) == grid
        assert [t.params["var_smoothing"] for t in tuned.trials] == grid


class TestALargerSpaceSpendsItsBudgetOnNewConfigurations:
    @pytest.mark.parametrize("seed", [0, 42, 7])
    def test_thirty_distinct_qpl_circuits(self, toy, seed):
        calls = []
        tuned = _function_study(toy, QPL_SPACE, QPL_DEFAULT, 30, calls, seed=seed)
        assert len(calls) == 30, "a configuration was fitted twice"
        assert len(set(_keys(calls))) == 30
        assert tuned.n_trials == 30 and len(tuned.trials) == 30
        assert len({tuple(sorted(t.params.items())) for t in tuned.trials}) == 30
        assert tuned.trials[0].is_default and tuned.trials[0].params == QPL_DEFAULT

    def test_the_best_trial_is_an_evaluated_one(self, toy):
        tuned = _function_study(toy, QPL_SPACE, QPL_DEFAULT, 30, [])
        numbers = {t.number: t for t in tuned.trials}
        assert tuned.best_trial in numbers
        assert dict(tuned) == numbers[tuned.best_trial].params
        assert tuned.score == numbers[tuned.best_trial].value
        assert tuned.trial_log()["best"] == tuned.best_trial
        assert sum(t["is_best"] for t in tuned.trial_log()["trials"]) == 1

    def test_a_small_space_the_sampler_keeps_revisiting_is_still_filled(self, toy):
        """40 points, budget 30: near the end most draws are repeats; forcing fills it."""
        calls = []
        space = {"bandwidth": BANDWIDTHS[:5], "reps": [1, 2, 3, 4, 6, 8, 10, 12]}
        _function_study(toy, space, {"bandwidth": 0.0491, "reps": 1}, 30, calls)
        assert len(calls) == 30 and len(set(_keys(calls))) == 30

    def test_a_failed_configuration_counts_once_and_is_not_retried(self, toy):
        calls = []
        fail_on = {"encoding": "ZZ", "reps": 4, "entanglement": "pairwise", "bandwidth": 1.0}
        tuned = _function_study(toy, QPL_SPACE, QPL_DEFAULT, 30, calls, fail_on=fail_on)
        assert len(calls) == 30 and len(set(_keys(calls))) == 30
        assert tuned.trials[0].state == "FAIL"
        assert sum(t.state == "FAIL" for t in tuned.trials) == 1

    def test_the_same_seed_gives_the_same_search(self, toy):
        first, second = [], []
        _function_study(toy, QPL_SPACE, QPL_DEFAULT, 30, first)
        _function_study(toy, QPL_SPACE, QPL_DEFAULT, 30, second)
        assert _keys(first) == _keys(second)


class TestARangeIsUnaffected:
    def test_a_continuous_dimension_uses_the_whole_budget(self, toy):
        calls = []
        space = {"bandwidth": {"low": 0.05, "high": 3.2, "log": True}, "reps": [1, 2]}
        tuned = _function_study(toy, space, {"bandwidth": 1.0, "reps": 1}, 12, calls)
        assert len(calls) == 12 and tuned.n_trials == 12


class TestTheRunner:
    def test_a_repeat_is_answered_from_memory_and_marked(self):
        space = build_search_space("x", {"a": [1, 2]})
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.RandomSampler(seed=0))
        evaluated = []

        def evaluate(trial, params):
            evaluated.append(params["a"])
            return float(params["a"])

        # Budget 1 of a 2-point space: not exhaustive, so the sampler proposes. Enqueue
        # the same point three times to force repeats deterministically.
        for _ in range(3):
            study.enqueue_trial({"a": 1})
        n = _tuning._optimize_distinct(study, evaluate, space, 1, seed=0)
        assert n == 1 and evaluated == [1]
        assert _tuning._best_distinct(study).number == 0

    def test_best_distinct_maps_a_repeat_back(self):
        space = build_search_space("x", {"a": [1, 2, 3]})
        study = optuna.create_study(direction="maximize")
        for value in (1, 2, 2):
            study.enqueue_trial({"a": value})
        _tuning._optimize_distinct(study, lambda trial, params: float(params["a"]),
                                   space, 2, seed=0)
        best = _tuning._best_distinct(study)
        assert best.params == {"a": 2} and "duplicate_of" not in best.user_attrs
