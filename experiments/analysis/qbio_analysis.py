"""Shared helpers for the ``collated_full1`` analysis notebook.

The notebook imports from here so that the heavy, easy-to-get-wrong pieces -- loading a
98 MB results table, importing ``fair_selection`` without dragging in qiskit, and
rebuilding the protocol's own validation-selection rule -- live in one tested place
rather than being retyped in several cells.

Sign convention throughout, matching ``qbiocode.utils.fair_selection``:

    delta = classical - quantum      delta > 0 classical ahead, delta < 0 quantum ahead
"""
from __future__ import annotations

import importlib.util
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

#: The two quantum arms and the nine classical arms of this sweep.
QUANTUM_ARMS = ("qsvc_opt", "pqk_opt")
CLASSICAL_ARMS = ("catboost_opt", "dt_opt", "lr_opt", "mlp_opt", "nb_opt",
                  "rf_opt", "svc_opt", "tabpfn_opt", "xgb_opt")

#: One cell of the design: the unit on which every arm was scored on identical rows.
CELL = ["Dataset", "embeddings", "iteration"]


def load_fair_selection(repo: Path | str):
    """Import ``qbiocode/utils/fair_selection.py`` without ``qbiocode/__init__.py``.

    The package ``__init__`` imports ``qiskit_ibm_runtime``, which an analysis
    environment need not have. ``fair_selection`` itself needs only one name from the
    package -- ``QUANTUM_MODELS``, the quantum-learner registry -- so that module is
    stubbed with a value copied verbatim from ``qbiocode/evaluation/model_run.py``, and
    :func:`check_registry_stub` asserts the copy still matches the repository.
    """
    repo = Path(repo)
    pkg = types.ModuleType("qbiocode"); pkg.__path__ = []
    ev = types.ModuleType("qbiocode.evaluation"); ev.__path__ = []
    mr = types.ModuleType("qbiocode.evaluation.model_run")
    mr.QUANTUM_MODELS = frozenset({"qsvc", "qnn", "vqc", "pqk", "qpl", "qelm"})
    sys.modules.setdefault("qbiocode", pkg)
    sys.modules.setdefault("qbiocode.evaluation", ev)
    sys.modules.setdefault("qbiocode.evaluation.model_run", mr)

    spec = importlib.util.spec_from_file_location(
        "fair_selection", repo / "qbiocode" / "utils" / "fair_selection.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fair_selection"] = mod      # dataclasses resolve __module__ here
    spec.loader.exec_module(mod)
    return mod


def check_registry_stub(repo: Path | str) -> frozenset:
    """Fail loudly if the stubbed ``QUANTUM_MODELS`` has drifted from the repository.

    A stub that silently fell behind the real registry would put a quantum arm on the
    classical side, which is exactly the bookkeeping error ``fair_selection``'s own
    docstring warns about, so it is checked rather than trusted.
    """
    src = (Path(repo) / "qbiocode" / "evaluation" / "model_run.py").read_text()
    hit = re.search(r"QUANTUM_MODELS\s*=\s*frozenset\(\{([^}]*)\}\)", src)
    if hit is None:
        raise AssertionError("could not find QUANTUM_MODELS in model_run.py")
    found = frozenset(re.findall(r'"([^"]+)"', hit.group(1)))
    expected = frozenset({"qsvc", "qnn", "vqc", "pqk", "qpl", "qelm"})
    if found != expected:
        raise AssertionError(f"registry drifted: repo has {sorted(found)}, "
                             f"the stub assumes {sorted(expected)}")
    return found


def load_results(collated: Path | str) -> pd.DataFrame:
    """``ModelResults.csv`` as a frame, with the family label the analysis groups on."""
    df = pd.read_csv(Path(collated) / "ModelResults.csv", low_memory=False)
    df["side"] = np.where(df["model"].isin(QUANTUM_ARMS), "quantum", "classical")
    df["family"] = df["Dataset"].map(dataset_family)
    return df


def dataset_family(name: str) -> str:
    """The group a dataset belongs to for leave-one-family-out checks.

    Real datasets group by source (``pmlb``, ``openml``, ``libsvm``). Synthetic ones group
    by *generator shape*, not by the ``shapes`` prefix: the three seeds and three
    complexity settings of ``torus`` share a label rule and a latent geometry, so they are
    not independent evidence about each other and must leave the design together.
    """
    stem = str(name).replace(".csv", "")
    if stem.startswith("shapes__"):
        base = stem[len("shapes__"):]
        base = re.sub(r"_k\d+_d\d+_n\d+_s\d+$", "", base)
        base = re.sub(r"_d\d+_n\d+_s\d+$", "", base)
        return f"shapes:{base}"
    return stem.split("__")[0]


def cell_matrix(df: pd.DataFrame, value: str) -> pd.DataFrame:
    """``[cell x model]`` matrix of ``value``: the paired layout every contrast uses.

    Within one cell all eleven arms were scored on byte-identical test rows, so a paired
    analysis down the columns is valid.
    """
    return df.pivot_table(index=CELL, columns="model", values=value)


#: The validation score the protocol selects on, and its tie-break -- exactly
#: ``fair_selection``'s defaults (``validation_col='tuning_score'``,
#: ``tiebreak_col='val_auc'``). ``tuning_score`` is the validation score in the run's
#: ``tuning_metric``, which here is balanced accuracy: the SAME metric as the test
#: column, so validation and test are compared like for like. ``val_auc`` is only a
#: tie-break. Balanced accuracy on a small validation fold takes few distinct values, and
#: ~29% of benchmark cells have a tied best ``tuning_score``.
VALIDATION_COL, TIEBREAK_COL = "tuning_score", "val_auc"
#: ``fair_selection``'s tie tolerance.
TIE_ATOL = 1e-12


def validation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """``[cell x (column, model)]``: :data:`VALIDATION_COL` and :data:`TIEBREAK_COL`.

    What every ``val`` argument in this module takes. Use ``val[VALIDATION_COL]`` for the
    validation score alone.
    """
    return pd.concat({VALIDATION_COL: cell_matrix(df, VALIDATION_COL),
                      TIEBREAK_COL: cell_matrix(df, TIEBREAK_COL)}, axis=1)


def validation_envelope(test: pd.DataFrame, val: pd.DataFrame,
                        arms) -> pd.Series:
    """Per cell, the test score of the arm with the best validation score among ``arms``.

    The protocol's own rule (``fair_selection._validation_side_scores``) on one side:
    best ``tuning_score``, ties within :data:`TIE_ATOL` narrowed by ``val_auc``, and a tie
    that remains scores the MEAN test score of the tied arms. The validation rows are
    disjoint from the test rows, so the chosen arm's test score carries no winner's
    curse. Reimplemented here -- rather than read out of ``WinnerReport`` -- because the
    central question of this analysis is what happens when the *arm list* changes, which
    means calling it on arbitrary subsets.

    ``val`` is :func:`validation_matrix`. A cell where no arm has both scores is NaN.
    """
    arms = list(arms)
    v = val[VALIDATION_COL][arms].to_numpy(float)
    tb = val[TIEBREAK_COL][arms].to_numpy(float)
    t = test[arms].to_numpy(float)
    ok = np.isfinite(v) & np.isfinite(t)
    v = np.where(ok, v, -np.inf)
    top = v.max(axis=1, keepdims=True)
    tied = ok & np.isclose(v, top, rtol=0.0, atol=TIE_ATOL)
    # Narrow ties by val_auc, unless a tied arm has none (then the tie stands).
    multi = tied.sum(axis=1) > 1
    breakable = multi & ~(tied & ~np.isfinite(tb)).any(axis=1)
    tbm = np.where(tied, tb, -np.inf)
    best_tb = tbm.max(axis=1, keepdims=True)
    narrowed = tied & np.isclose(tbm, best_tb, rtol=0.0, atol=TIE_ATOL)
    tied = np.where(breakable[:, None], narrowed, tied)
    held = np.where(tied, t, np.nan)
    with np.errstate(invalid="ignore"):
        score = np.nanmean(held, axis=1)
    score[~ok.any(axis=1)] = np.nan
    return pd.Series(score, index=test.index, name="+".join(arms))


def validation_pick_labels(test: pd.DataFrame, val: pd.DataFrame, arms) -> pd.Series:
    """Per cell, the arm :func:`validation_envelope` picks; ``a|b`` for a tie that stands."""
    arms = list(arms)
    out = []
    for (cell, trow), (_, vrow), (_, brow) in zip(
            test[arms].iterrows(), val[VALIDATION_COL][arms].iterrows(),
            val[TIEBREAK_COL][arms].iterrows()):
        cand = [a for a in arms if np.isfinite(vrow[a]) and np.isfinite(trow[a])]
        if not cand:
            out.append(""); continue
        top = max(vrow[a] for a in cand)
        tied = [a for a in cand if abs(vrow[a] - top) <= TIE_ATOL]
        if len(tied) > 1 and all(np.isfinite(brow[a]) for a in tied):
            best = max(brow[a] for a in tied)
            tied = [a for a in tied if abs(brow[a] - best) <= TIE_ATOL]
        out.append("|".join(sorted(tied)))
    return pd.Series(out, index=test.index, name="pick")


def per_dataset_delta(test: pd.DataFrame, val: pd.DataFrame,
                      classical=CLASSICAL_ARMS, quantum=QUANTUM_ARMS) -> pd.Series:
    """One ``delta`` per dataset: the mean over its cells of classical - quantum.

    The dataset, not the fold, is the unit of independence (folds of one dataset share
    training rows), so every corpus-level statement in the notebook is computed on this
    series.
    """
    d = validation_envelope(test, val, classical) - validation_envelope(test, val, quantum)
    return d.groupby(level=0).mean()


def fisher_pooled_rho(groups) -> float:
    """Fisher-z average of per-group Spearman rho, weighted by ``n - 3``.

    Pooling ranks across groups of very unequal size instead -- as a single Spearman on
    within-group ranks does -- lets the largest group dominate and inflates the
    correlation; this keeps each group's rho on its own scale before averaging.
    """
    rs, ws = [], []
    for rho, n in groups:
        if not np.isfinite(rho) or n < 5:
            continue
        rs.append(np.clip(rho, -0.999, 0.999))
        ws.append(n - 3)
    if len(rs) < 2:
        return np.nan
    return float(np.tanh(np.average(np.arctanh(rs), weights=ws)))


# ---------------------------------------------------------------------------
# The merged corpus: full1 (tabular) + tcga1 (RNA-seq)
# ---------------------------------------------------------------------------

#: ``run`` values of the two sweeps, and the corpus label each maps to. The corpus, not
#: the run, is what the analysis conditions on: a later tabular sweep would join
#: ``tabular`` rather than become a third thing.
RUN_TO_CORPUS = {"full1": "tabular", "tcga1": "tcga", "tcgameth1": "tcgameth"}

#: Rows expected per run, asserted on load. A merge that silently writes one corpus --
#: or a truncated ``to_csv`` -- produces a file that looks analysable and is not; this
#: project has already had both.
EXPECTED_ROWS = {"full1": 33990, "tcga1": 6270, "tcgameth1": 6270}
#: The runs ``ModelResults_merged.csv`` holds. ``ModelResults_merged_meth.csv`` adds
#: ``tcgameth1`` (TCGA DNA methylation); pass ``runs=`` to load it.
DEFAULT_RUNS = ("full1", "tcga1")


def load_merged(path: Path | str, *, strict: bool = True, runs=DEFAULT_RUNS) -> pd.DataFrame:
    """The merged ``ModelResults`` of both sweeps, validated on the way in.

    Args:
        path: the merged CSV.
        strict: raise when a run's row count differs from :data:`EXPECTED_ROWS`, when a
            run is missing, or when any row lacks a model. Pass False only to inspect a
            file you already know is incomplete.
        runs: the runs the file must hold, exactly (default :data:`DEFAULT_RUNS`).

    Returns:
        The frame, plus ``side`` (quantum/classical), ``family`` (for
        leave-one-family-out) and ``corpus`` (tabular/tcga).

    Raises:
        ValueError: under ``strict``, naming what is wrong. Loudly, because every
            failure mode seen so far has produced a file that reads fine.
    """
    df = pd.read_csv(Path(path), low_memory=False)
    problems = []
    if "run" not in df.columns:
        problems.append("no 'run' column: the merge did not label its inputs, so the "
                        "two corpora cannot be told apart")
    else:
        counts = df["run"].value_counts(dropna=False).to_dict()
        wanted = {run: EXPECTED_ROWS[run] for run in runs}
        for run, expected in wanted.items():
            got = int(counts.get(run, 0))
            if got != expected:
                problems.append(f"run {run!r}: {got} rows, expected {expected}")
        unknown = set(counts) - set(wanted)
        if unknown:
            problems.append(f"unexpected run value(s) {unknown}")
    for column in ("model", "iteration", "Dataset"):
        if column in df.columns and df[column].isna().any():
            problems.append(f"{int(df[column].isna().sum())} row(s) with no {column} "
                            f"-- a truncated write leaves exactly this")
    if problems and strict:
        raise ValueError("merged results are not usable:\n  - " + "\n  - ".join(problems))
    for message in problems:
        print(f"  !! {message}")

    df["side"] = np.where(df["model"].isin(QUANTUM_ARMS), "quantum", "classical")
    df["family"] = df["Dataset"].map(dataset_family)
    df["corpus"] = df["run"].map(RUN_TO_CORPUS)
    return df


def validation_reliability(df: pd.DataFrame, arms=None) -> pd.Series:
    """Per CELL, Spearman rho across the arms between validation and test balanced accuracy.

    The precondition of the whole winner analysis, and not a given. Selection picks one
    arm per cell (dataset x embedding x split) from validation alone, so what it needs is
    that, *within a cell*, validation ranks the arms the way test does. That is what this
    measures: one rho per cell, over that cell's arms, validation ``tuning_score`` against
    test ``balanced_accuracy`` (same metric). Where it is near zero the rule picks noise,
    and "arm X won" describes the draw rather than the arm.

    An earlier version correlated each arm's scores across ALL cells of a corpus. That
    mostly measured dataset difficulty -- an easy dataset scores high on both -- and gave
    +0.87 on the tabular corpus where the per-cell figure is about +0.46. A cell whose
    validation scores are all equal has no rank and gives NaN.

    Returns:
        One rho per cell, indexed by :data:`CELL`.
    """
    arms = list(arms or (list(CLASSICAL_ARMS) + list(QUANTUM_ARMS)))
    test = cell_matrix(df, "balanced_accuracy").reindex(columns=arms)
    val = cell_matrix(df, VALIDATION_COL).reindex(columns=arms)
    ok = test.notna().all(axis=1) & val.notna().all(axis=1)
    t, v = test[ok], val[ok]
    rho = [pd.Series(a).corr(pd.Series(b), method="spearman")
           for a, b in zip(t.to_numpy(float), v.to_numpy(float))]
    return pd.Series(rho, index=t.index, name="val_to_test_rho")


def arm_agreement(df: pd.DataFrame, arms=None) -> pd.Series:
    """Per arm, mean over datasets of the within-dataset rho between validation and test.

    The per-arm view, with dataset difficulty removed: for one arm and one dataset, does a
    split where it validates higher also test higher? Answers whether an arm's own
    validation score is informative, which selection does not need but tuning does.
    """
    arms = list(arms or (list(CLASSICAL_ARMS) + list(QUANTUM_ARMS)))
    test = cell_matrix(df, "balanced_accuracy")
    val = cell_matrix(df, VALIDATION_COL)
    out = {}
    for arm in arms:
        if arm not in test.columns:
            continue
        per_ds = [test.loc[ds, arm].corr(val.loc[ds, arm], method="spearman")
                  for ds in test.index.get_level_values(0).unique()]
        out[arm] = np.nanmean(per_ds)
    return pd.Series(out, name="within_dataset_rho").sort_values(ascending=False)


def cluster_of(datasets, repo: Path | str = None, mapping=None) -> pd.Series:
    """The cluster-robust unit of each dataset, from ``meta_regression.dataset_family``.

    Distinct from :func:`dataset_family` above, which groups for leave-one-family-out:
    that one splits ``shapes`` by generator shape, this one is what the corpus-level
    tests resample. The 19 TCGA cohorts are ONE cluster here
    (``meta_regression.SINGLE_CLUSTER_SOURCES``) -- pass ``mapping={id: id}`` to get the
    per-cohort alternative for a sensitivity check.
    """
    from qbiocode.utils.meta_regression import dataset_family as cluster_fn

    stems = pd.Index(datasets).astype(str).str.replace(".csv", "", regex=False)
    return pd.Series([cluster_fn(s, mapping=mapping) for s in stems],
                     index=pd.Index(datasets), name="cluster")


def cluster_bootstrap_ci(values, clusters, *, n_boot: int = 10000, seed: int = 0,
                         alpha: float = 0.05):
    """``(mean, lo, hi)`` of ``values``, resampling CLUSTERS with replacement.

    Resampling datasets would treat 19 TCGA cohorts as 19 independent draws; they share
    an assay, a pipeline and a label definition, so their errors are correlated and the
    interval would be too narrow. Resampling clusters absorbs that.
    """
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    ok = np.isfinite(values)
    values, clusters = values[ok], clusters[ok]
    groups = [values[clusters == c] for c in pd.unique(clusters)]
    if len(groups) < 2:
        return float(np.mean(values)), np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        draws[i] = np.mean(np.concatenate([groups[j] for j in pick]))
    return (float(np.mean(values)),
            float(np.quantile(draws, alpha / 2)),
            float(np.quantile(draws, 1 - alpha / 2)))


# ---------------------------------------------------------------------------
# The Region A quantum-tuning campaign (full1-qt-* / tcga1-qt-*)
# ---------------------------------------------------------------------------

#: The three measurements of the campaign, in the order every table and figure uses.
MEASUREMENTS = ("rdm1", "rdm2_nn", "rdm2")


def load_regiona(path: Path | str) -> pd.DataFrame:
    """``ModelResults_regionA.csv`` (``experiments/pilot10/merge_regiona.py``), checked.

    The ``model`` column there carries the measurement, ``pqk_opt@rdm2``; this adds
    ``arm`` (``pqk_opt``, ``qpl_opt_catboost``, ...) beside it. Incomplete runs are
    expected: nothing here asserts a row count, and every contrast built on it is
    restricted to the cells both of its sides have.
    """
    df = pd.read_csv(Path(path), low_memory=False)
    missing = {"run", "corpus", "measurement", "model", VALIDATION_COL,
               TIEBREAK_COL} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: no {sorted(missing)} column(s) -- not written by "
                         f"merge_regiona.py")
    if df["model"].isna().any():
        raise ValueError(f"{path}: {int(df['model'].isna().sum())} row(s) with no model "
                         f"-- a truncated write leaves exactly this")
    df["arm"] = df["model"].str.split("@").str[0]
    return df


def cell_series(df: pd.DataFrame, model: str, value: str) -> pd.Series:
    """One model's ``value`` per cell, indexed by :data:`CELL`; empty if it has none."""
    g = df[df["model"] == model]
    return g.set_index(CELL)[value].astype(float).dropna()


def paired_by_dataset(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    """Per dataset, the mean over SHARED cells of ``a - b``, and how many cells that is.

    The only comparison an incomplete run supports: a dataset's cells that one side has
    not reached yet are left out of both sides, rather than averaging a full baseline
    against a partial replacement.
    """
    both = a.index.intersection(b.index)
    d = (a.loc[both] - b.loc[both])
    return (d.groupby(level=0).agg(["mean", "size"])
            .rename(columns={"mean": "diff", "size": "cells"}))


def add_arm(test: pd.DataFrame, val: pd.DataFrame, df: pd.DataFrame, model: str,
            as_arm: str = None):
    """``test``/``val`` with ``model`` (a row label of ``df``) added as column ``as_arm``.

    ``val`` is :func:`validation_matrix`-shaped; both of its columns are filled. A cell
    ``model`` has not reached is NaN. Returns new frames; the inputs are untouched.
    """
    as_arm = as_arm or model
    test, val = test.copy(), val.copy()
    test[as_arm] = cell_series(df, model, "balanced_accuracy").reindex(test.index)
    for col in (VALIDATION_COL, TIEBREAK_COL):
        val[(col, as_arm)] = cell_series(df, model, col).reindex(val.index)
    return test, val.sort_index(axis=1)


def replace_arm(test: pd.DataFrame, val: pd.DataFrame, arm: str,
                df: pd.DataFrame, model: str):
    """``test``/``val`` with ``arm``'s column replaced by ``model`` on the cells it reached.

    Returns ``(test, val, covered)``: copies with the replacement, and the index of the
    cells it reached. A cell the new run has not reached keeps nothing of either -- the
    caller restricts to ``covered``, so "before" and "after" are the same cells.
    """
    new_t = cell_series(df, model, "balanced_accuracy")
    new_v = {c: cell_series(df, model, c) for c in (VALIDATION_COL, TIEBREAK_COL)}
    covered = new_t.index.intersection(test.index)
    for s in new_v.values():
        covered = covered.intersection(s.index)
    test, val = test.copy(), val.copy()
    test.loc[covered, arm] = new_t.loc[covered].values
    for col, s in new_v.items():
        val.loc[covered, (col, arm)] = s.loc[covered].values
    return test, val, covered


def validation_pick(df: pd.DataFrame, models, value: str = "balanced_accuracy"):
    """Per cell, the test score of whichever of ``models`` the protocol's rule picks.

    Applied across the measurements of one arm: it picks a measurement per cell from
    validation alone (:func:`validation_envelope`), so its test score is as honest as any
    single arm's. Only cells where every one of ``models`` landed are kept -- picking
    among whatever has finished would favour the cheap measurement.
    """
    test = pd.concat({m: cell_series(df, m, value) for m in models}, axis=1).dropna()
    val = pd.concat({col: pd.concat({m: cell_series(df, m, col) for m in models}, axis=1)
                     for col in (VALIDATION_COL, TIEBREAK_COL)}, axis=1).dropna()
    both = test.index.intersection(val.index)
    return validation_envelope(test.loc[both], val.loc[both], list(models))


# ---------------------------------------------------------------------------
# The Region A width campaign (full1-d24-* / tcga1-d24-*): 24 qubits on aer_mps
# ---------------------------------------------------------------------------

def split_pair(new: pd.Series, old: pd.Series) -> pd.DataFrame:
    """``[(Dataset, iteration)] x {new, old}``: two runs' scores paired on the SPLIT.

    The d24 run embeds a dataset differently from the 8-qubit one, so a cell-for-cell
    pairing does not exist for every dataset. A 14-23-feature dataset ran unembedded at
    24 qubits (``none``) but on ``pca``/``umap`` at 8; its new split score is compared
    with the mean of the old split's embeddings, and only splits where the old run has
    all of them are kept. A dataset embedded both times is paired cell by cell first
    and then averaged per split over the embeddings BOTH sides have, so a split the new
    run finished on pca but not umap is not compared against pca+umap.
    """
    parts = []
    for ds in new.index.get_level_values(0).unique():
        n = new[new.index.get_level_values(0) == ds]
        o = old[old.index.get_level_values(0) == ds]
        if o.empty:
            continue
        new_embs = set(n.index.get_level_values(1))
        old_embs = set(o.index.get_level_values(1))
        if new_embs == {"none"} and "none" not in old_embs:
            og = o.groupby(level=["Dataset", "iteration"]).agg(["mean", "size"])
            og = og.loc[og["size"] == len(old_embs), "mean"]
            ng = n.groupby(level=["Dataset", "iteration"]).mean()
        else:
            both = n.index.intersection(o.index)
            ng = n.loc[both].groupby(level=["Dataset", "iteration"]).mean()
            og = o.loc[both].groupby(level=["Dataset", "iteration"]).mean()
        parts.append(pd.concat({"new": ng, "old": og}, axis=1).dropna())
    if not parts:
        return pd.DataFrame(columns=["new", "old"])
    return pd.concat(parts)
