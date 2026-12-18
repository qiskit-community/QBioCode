# Copyright 2026, IBM Corporation.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ====== Base class imports ======
import numpy as np
import pandas as pd
import contextlib
import logging
from collections import Counter
from collections.abc import Sequence
import pickle
import os
import re
import csv
import socket
import time
# ====== Hydra imports ======
import hydra

# ====== Scikit-learn imports ======
from sklearn.model_selection import train_test_split

# ====== Qiskit imports ======
from qiskit_algorithms.utils import algorithm_globals

import sys

#: Best-effort guess at the checkout root, kept because ``folder_path`` in every
#: shipped config is written relative to it. The substitution only lands when the
#: current directory really does sit under one literally named ``QBioCode``, which
#: is not true of a GitHub source zip (``QBioCode-main``), a lowercase clone, or a
#: pip install -- hence ``_resolve_input_folder`` below rather than this alone.
#:
#: :meta private:
#:
#: Private to autodoc deliberately: its value is whatever directory the *documenting*
#: process ran in, so publishing it wrote the doc builder's own absolute filesystem
#: path into the API page on GitHub Pages.
dir_home = re.sub( 'QBioCode.*', 'QBioCode', os.getcwd() )
if os.path.isdir(dir_home):
    sys.path.append( dir_home )


def _resolve_input_folder(folder_path):
    """Return an existing directory for ``folder_path``, or ``None``.

    Candidates, in order:

    1. ``folder_path`` itself -- absolute, or relative to the current directory.
    2. ``folder_path`` under each ancestor of the current directory. This is what
       makes the tutorials work from a checkout whose top directory is not called
       ``QBioCode``: run from ``QBioCode-main/tutorial/QProfiler`` with
       ``folder_path: tutorial/QProfiler/data/ld_data``, candidate 1 points two
       levels too deep and the ``QBioCode``-derived root below does not exist,
       while the ancestor walk finds the real one.
    3. ``folder_path`` under a checkout root derived from the *current* directory.
    4. ``folder_path`` under ``dir_home``, the same root derived from the directory
       this module was imported from. Last, deliberately: ``dir_home`` is frozen at
       import time, so in a long-lived process (a notebook kernel, a test session)
       it can name a different checkout than the one the caller is standing in, and
       ranking it above the ancestor walk let a stale root silently win.
    """
    here = os.path.abspath(os.getcwd())
    candidates = [folder_path]
    while True:
        candidates.append(os.path.join(here, folder_path))
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    derived = re.sub("QBioCode.*", "QBioCode", os.path.abspath(os.getcwd()))
    candidates.append(os.path.join(derived, folder_path))
    candidates.append(os.path.join(dir_home, folder_path))
    for candidate in candidates:
        if os.path.isdir(candidate):
            return candidate
    return None

# ====== Scaling and encoding functions imports ======
from qbiocode import scale_train_test, feature_encoding
from qbiocode import get_embeddings, resolve_embeddings
from qbiocode.embeddings import DEFAULT_EMBEDDING_MIN_FEATURES
from qbiocode.embeddings import check_embedding_name, is_transductive
# ====== Evaluation functions imports ====
#from qmlbench.evaluation.dataset_evaluation_no_var_threshold import evaluate2 # use this for moons/circles data, otherwise you'll run into an error with finding no features with minimum variance threshold
from qbiocode import evaluate
from qbiocode import model_run
from qbiocode.apps.qprofiler import embedding_cache as emb_cache
from qbiocode.apps.qprofiler import resume
from qbiocode.apps.qprofiler import split_manifest
from qbiocode.evaluation import protocol
from qbiocode.utils import dataset_io

#: Config keys ``main`` reads unconditionally. Reported together rather than one
#: KeyError at a time, so a hand-written config can be fixed in a single pass.
_REQUIRED_CONFIG_KEYS = (
    "folder_path", "file_dataset", "embeddings", "n_components", "model",
    "seed", "q_seed", "test_size", "iter", "scaling", "backend", "n_jobs",
)

#: The keys of ``_REQUIRED_CONFIG_KEYS`` that only ``split_mode: internal`` reads. Under
#: ``split_mode: manifest`` the splits come from the manifest, so neither is required.
_INTERNAL_SPLIT_KEYS = ("test_size", "iter")

#: The row ids of one manifest-mode pass, stored in its results.pkl summary. They are
#: cleared with the per-model keys before each pass, so a pass never carries another
#: pass's rows.
_SPLIT_INDEX_KEYS = ("train_idx", "fit_idx", "val_idx", "test_idx")


def _resolve_scaling(scaling):
    """Resolve the ``scaling`` config value to a scaler name for ``scale_train_test``.

    The shipped config writes ``scaling: ['True']`` and the original code tested
    it with ``'True' in args['scaling']``. That substring test accepted
    ``'MinMaxScalerTrue'``, silently ignored ``['true']``, and raised
    ``TypeError: argument of type 'bool' is not iterable`` for the most natural
    YAML of all -- ``scaling: true``. All four spellings are accepted here, and
    anything else is named as an error instead of quietly disabling scaling.

    The single-element unwrapping tests ``Sequence`` rather than ``list``: Hydra
    hands the config over as ``omegaconf.ListConfig``, which is a ``Sequence``
    but *not* a ``list`` subclass, so an ``isinstance(value, list)`` test passes
    every dict-based unit test and then rejects the shipped config's own
    ``scaling: ['True']`` on the real CLI path.

    Returns:
        str: ``'MinMaxScaler'``, ``'StandardScaler'`` or ``'None'``.

    Raises:
        ValueError: if the value is not a recognized flag or scaler name.
    """
    value = scaling
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 1:
            raise ValueError(
                f"scaling accepts a single value; got {list(value)!r}. Use "
                f"scaling: ['True'], scaling: false, or a scaler name."
            )
        value = value[0]
    if isinstance(value, bool):
        return "MinMaxScaler" if value else "None"
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "1"):
            return "MinMaxScaler"
        if lowered in ("false", "no", "0", "none"):
            return "None"
        if lowered == "minmaxscaler":
            return "MinMaxScaler"
        if lowered == "standardscaler":
            return "StandardScaler"
    raise ValueError(
        f"Unrecognized scaling {scaling!r}. Accepted: true/false (or ['True'] / "
        f"['False'] as the shipped config writes it), 'MinMaxScaler', "
        f"'StandardScaler', or 'None'."
    )


def _resolve_backend_alias(args, log):
    """Rewrite ``args['backend']`` from a config-facing alias to the internal name.

    The aliases (``statevector_simulator``, ``mps_simulator``) say which *simulator*
    runs, which the internal pair (``backend``, ``sim_method``) only says together.
    :func:`qbiocode.utils.qutils.normalize_backend` does that translation, but it was
    applied inside ``get_backend_session`` -- and eight other sites read the raw string
    and branch on ``args["backend"] != "simulator"``
    (:mod:`qbiocode.embeddings.embed`,
    ``compute_qsvc``/``qnn``/``vqc``/``pqk``/``qpl``/``qelm``,
    and ``ensure_tuning_is_affordable``). An alias reaching those comparisons is not an
    unknown-value error: ``statevector_simulator != "simulator"`` is simply *true*, so
    every one of them would take its hardware branch -- building a pass manager, and
    refusing to tune at all -- while the session itself ran locally as asked. Nothing
    raises; the run is just wrong and slow.

    So the alias is resolved once, here, before any of that code sees the config.
    ``normalize_backend`` is idempotent, so ``get_backend_session`` normalising again
    later is harmless.

    Args:
        args: the run config, mutated in place.
        log: logger for the resolution line.
    """
    from qbiocode.utils.qutils import normalize_backend

    raw = args.get("backend")
    resolved = normalize_backend(args)
    if resolved.get("backend") == raw and "sim_method" not in resolved:
        return
    try:
        from omegaconf import DictConfig, OmegaConf

        if isinstance(args, DictConfig):
            OmegaConf.set_struct(args, False)
    except ImportError:  # pragma: no cover - omegaconf ships with hydra
        pass
    args["backend"] = resolved["backend"]
    if "sim_method" in resolved:
        args["sim_method"] = resolved["sim_method"]
    if resolved["backend"] != raw:
        log.info(
            f"backend {raw!r} resolved to backend={resolved['backend']!r}"
            + (
                f", sim_method={resolved['sim_method']!r}"
                if "sim_method" in resolved
                else ""
            )
        )


def _resolve_model_lists(args, log):
    """Build ``args['model']`` from ``classical_model`` plus ``quantum_model``.

    Two lists instead of one, because the single ``model`` list mixed two populations
    whose costs differ by three orders of magnitude and whose results are compared
    *against each other*. Reading a run's scope off one flat list meant counting which
    names happened to be quantum; and a model filed on the wrong side of that
    comparison -- ``qsvc`` written into what the reader believed was the classical
    arm -- was invisible, because ``model`` has no notion of sides. Splitting the key
    makes the side an assertion the config states and this function checks.

    ``model`` remains the internal name: everything downstream
    (:mod:`qbiocode.evaluation.model_run`, the results columns, the tuning dispatch)
    reads ``args['model']``, and rewriting those would be a much larger change for no
    gain. So the two config keys are joined here, once, before any validation runs.

    Precedence:
      * Either new key present -> ``model`` is *derived* (classical first, then
        quantum) and an explicitly written ``model`` is an error rather than a
        silently-ignored key or a third source of truth.
      * Neither present -> ``model`` is required, exactly as before. Every existing
        config keeps working.

    Args:
        args: the run config, mutated in place so the rest of the run sees ``model``.
        log: logger for the resolution line.

    Raises:
        ValueError: if a classical name appears under ``quantum_model`` or vice versa,
            if either list holds duplicates, or if ``model`` is written alongside them.
    """
    from qbiocode.evaluation.model_run import QUANTUM_MODELS

    has_split = "classical_model" in args or "quantum_model" in args
    if not has_split:
        if "model" not in args:
            raise ValueError(
                "Config names none of 'model', 'classical_model' or 'quantum_model'. "
                "Prefer the two-list form: classical_model: ['lr', ...] and "
                "quantum_model: ['qsvc', ...]."
            )
        return

    if "model" in args and args["model"]:
        raise ValueError(
            "Config sets 'model' as well as 'classical_model'/'quantum_model'. "
            "'model' is derived from the other two, so writing all three leaves no "
            "single answer to which models run. Delete the 'model' line."
        )

    classical = [str(m) for m in (args.get("classical_model") or [])]
    quantum = [str(m) for m in (args.get("quantum_model") or [])]

    # Checked here, where the two lists still exist as separate objects. Once they are
    # concatenated, model_run can only report that a name is unknown -- not that a
    # known name was filed under the wrong population, which is the mistake that
    # corrupts a quantum-vs-classical comparison without failing anything.
    misfiled_q = [m for m in classical if m in QUANTUM_MODELS]
    if misfiled_q:
        raise ValueError(
            f"classical_model names quantum model(s) {misfiled_q}. The quantum models "
            f"are {sorted(QUANTUM_MODELS)}; move these to quantum_model. Left here "
            f"they would run normally and be counted as classical baselines."
        )
    misfiled_c = [m for m in quantum if m not in QUANTUM_MODELS]
    if misfiled_c:
        raise ValueError(
            f"quantum_model names {misfiled_c}, which {'is' if len(misfiled_c) == 1 else 'are'} "
            f"not quantum. The quantum models are {sorted(QUANTUM_MODELS)}; move these "
            f"to classical_model."
        )

    merged = classical + quantum
    duplicated = sorted({m for m in merged if merged.count(m) > 1})
    if duplicated:
        raise ValueError(
            f"Duplicate model(s) {duplicated} across classical_model and "
            f"quantum_model; each model may appear once."
        )
    if not merged:
        raise ValueError(
            "classical_model and quantum_model are both empty; there is nothing to "
            "fit."
        )

    # Hydra composes the config in struct mode, which rejects assignment to a key the
    # YAML does not define -- and the point here is that the YAML no longer defines
    # 'model'. Unlocked for this one assignment, and only when the object is a
    # DictConfig; a plain dict (the unit tests, and any direct caller) needs nothing.
    try:
        from omegaconf import DictConfig, OmegaConf

        if isinstance(args, DictConfig):
            OmegaConf.set_struct(args, False)
    except ImportError:  # pragma: no cover - omegaconf ships with hydra
        pass
    args["model"] = merged
    log.info(
        f"model resolved from classical_model + quantum_model: "
        f"{len(classical)} classical {classical} + {len(quantum)} quantum {quantum}"
    )


def _validate_config(args, log):
    """Check the whole config before any dataset is read.

    A QProfiler run is long: loading data, splitting, embedding and fitting
    quantum models takes minutes to hours. Every check below used to fire deep
    into that run, or not at all -- an empty ``embeddings`` list, or an ``iter``
    of 0, simply produced no results and exited 0, which is indistinguishable
    from a run whose models all failed.

    Returns:
        str: the resolved scaler name, so ``main`` does not re-derive it.

    Raises:
        ValueError: naming the offending key, the value received, and what is
            accepted.
    """
    split_mode = _split_mode(args)
    required = [
        k for k in _REQUIRED_CONFIG_KEYS
        if split_mode == "internal" or k not in _INTERNAL_SPLIT_KEYS
    ]
    missing = [k for k in required if k not in args]
    if missing:
        raise ValueError(
            f"Config is missing required key(s): {missing}. Start from the "
            f"packaged configs/config.yaml, which defines all of "
            f"{list(_REQUIRED_CONFIG_KEYS)}."
        )

    if split_mode == "internal":
        if not isinstance(args["iter"], int) or isinstance(args["iter"], bool) or args["iter"] < 1:
            raise ValueError(
                f"iter is the number of train/test splits and must be a positive "
                f"integer; got {args['iter']!r}. A value of 0 produces no results at "
                f"all while still exiting successfully."
            )
        if not 0.0 < float(args["test_size"]) < 1.0:
            raise ValueError(
                f"test_size is a proportion and must be strictly between 0 and 1; "
                f"got {args['test_size']!r}."
            )
    else:
        _validate_manifest_mode(args)
    n_components = args["n_components"]
    if (
        not isinstance(n_components, int)
        or isinstance(n_components, bool)
        or n_components < 1
    ):
        raise ValueError(
            f"n_components is the embedding width and must be a positive integer; "
            f"got {n_components!r}."
        )
    if not isinstance(args["n_jobs"], int) or args["n_jobs"] == 0:
        raise ValueError(
            f"n_jobs must be a non-zero integer (-1 means all cores); got "
            f"{args['n_jobs']!r}."
        )

    # Validated here rather than left to resolve_embeddings, which runs after the first
    # dataset has been loaded, split and scaled -- minutes into a run, for a typo.
    min_features = args.get("embedding_min_features", DEFAULT_EMBEDDING_MIN_FEATURES)
    if (
        isinstance(min_features, bool)
        or not isinstance(min_features, int)
        or min_features < 0
    ):
        raise ValueError(
            f"embedding_min_features is the feature count a dataset must exceed before "
            f"an embedding is applied, and must be a non-negative integer; got "
            f"{min_features!r}. Use 0 to embed regardless of width; omit the key for the "
            f"default of {DEFAULT_EMBEDDING_MIN_FEATURES}."
        )

    embeddings = list(args["embeddings"])
    if not embeddings:
        raise ValueError(
            "embeddings is empty; there is nothing to profile. Use ['none'] to "
            "run the models on the unreduced features."
        )
    # Validated as a set, up front: a typo in the last of six embeddings used to
    # surface only after the first five had been embedded and modelled.
    for name in embeddings:
        check_embedding_name(name)

    models = list(args["model"])
    if not models:
        raise ValueError(
            "model is empty; there is nothing to fit. See "
            "qbiocode.evaluation.model_run for the available model names."
        )

    # Checked here, not when the first cached embedding is read: that is after the first
    # dataset has been loaded and evaluated.
    _embedding_cache_dir(args)
    # Same reason: a relative skip_existing is an error, and finding that out after the
    # first pass has been fitted would waste exactly the work the key exists to save.
    _skip_existing_root(args)

    scaler_name = _resolve_scaling(args["scaling"])
    log.info(f"Feature scaling resolved to: {scaler_name}")
    return scaler_name


def _split_mode(args):
    """``args['split_mode']``: ``'internal'`` (the default) or ``'manifest'``.

    ``internal`` draws ``iter`` stratified train/test splits itself, at ``seed + iter``.
    ``manifest`` reads the outer folds, and the validation rows of each, from the frozen
    manifest of every dataset (:mod:`qbiocode.apps.qprofiler.split_manifest`).

    Raises:
        ValueError: if the value is neither.
    """
    value = args.get("split_mode")
    if value is None:
        return "internal"
    mode = str(value).strip().lower()
    if mode not in protocol.SPLIT_MODES:
        raise ValueError(
            f"split_mode must be one of {list(protocol.SPLIT_MODES)}; got {value!r}."
        )
    return mode


def _split_selection(args):
    """The ``splits`` config key as :meth:`SplitManifest.select` takes it.

    ``'all'`` (the default, also when the key is absent or null), one global iteration,
    or a list of them. Iterations are 1-based: ``repeat * k + fold + 1``.

    Raises:
        ValueError: if the value is none of these.
    """
    value = args.get("splits", "all")
    if value is None or (isinstance(value, str) and value.strip().lower() == "all"):
        return "all"
    if isinstance(value, bool):
        raise ValueError(f"splits must be 'all', an iteration or a list of them; got {value!r}.")
    if isinstance(value, (int, np.integer)):
        values = [value]
    elif isinstance(value, str):
        try:
            values = [int(token) for token in value.replace(",", " ").split()]
        except ValueError:
            values = None
    elif isinstance(value, Sequence):
        values = list(value)
    else:
        values = None
    if (
        not values
        or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in values)
        or any(int(v) < 1 for v in values)
    ):
        raise ValueError(
            f"splits must be 'all', a 1-based global iteration (repeat * k + fold + 1) "
            f"or a list of them; got {value!r}."
        )
    return [int(v) for v in values]


def _split_dir(args):
    """The directory ``split_dir`` resolves to, found the way ``folder_path`` is.

    Raises:
        ValueError: if the key is unset or names no directory.
    """
    value = args.get("split_dir")
    if value is None or not str(value).strip():
        raise ValueError(
            "split_mode: manifest needs split_dir, the directory holding one "
            "<dataset stem>.json manifest per dataset (benchmark/make_splits.py writes it)."
        )
    folder = os.path.expanduser(str(value).strip()).replace('/', os.sep).replace('\\', os.sep)
    resolved = _resolve_input_folder(folder)
    if resolved is None:
        raise ValueError(
            f"split_dir {value!r} is not a directory. It was looked for as given and "
            f"under every parent of the current directory ({os.getcwd()!r})."
        )
    return resolved


def _validate_manifest_mode(args):
    """The settings ``split_mode: manifest`` requires, checked before any data is read.

    The protocol tunes every arm inside every outer fold, with the same trial budget,
    scored on the manifest's validation rows. So tuning must be on for both sides, no
    tuned configuration may be reused across folds, and the search must be one that
    honours ``n_trials`` (``tuner: grid`` fits every combination instead). No validation
    row may reach a trial, so every embedding must be inductive.

    Raises:
        ValueError: naming the key that breaks the protocol.
    """
    from qbiocode.evaluation.model_run import QUANTUM_MODELS

    _split_dir(args)
    _split_selection(args)
    if args.get("grid_search") is not True:
        raise ValueError(
            f"split_mode: manifest tunes every model inside every outer fold, so it needs "
            f"grid_search: True; got {args.get('grid_search')!r}."
        )
    quantum = [m for m in args["model"] if m in QUANTUM_MODELS]
    if quantum and args.get("tune_quantum") is not True:
        raise ValueError(
            f"split_mode: manifest gives every arm the same tuning budget, so the quantum "
            f"model(s) {quantum} need tune_quantum: True; got {args.get('tune_quantum')!r}."
        )
    if args.get("freeze_quantum_params"):
        raise ValueError(
            "split_mode: manifest tunes every fold on its own validation rows, so "
            "freeze_quantum_params must be False: a configuration frozen on one fold "
            "would be reused on folds whose test rows it was tuned on."
        )
    tuner = str(args.get("tuner", "optuna")).strip().lower()
    if tuner == "grid":
        raise ValueError(
            "split_mode: manifest needs tuner: optuna. tuner: grid fits every "
            "combination and ignores n_trials, so the arms' budgets could not be equal."
        )
    # A transductive embedding is fit on the stacked train and test rows; at the tuning
    # stage those are the fit and validation rows, so validation features would shape
    # the features every trial is fit on.
    transductive = [e for e in args["embeddings"] if is_transductive(e)]
    if transductive:
        raise ValueError(
            f"split_mode: manifest keeps the validation rows out of every trial, even out "
            f"of preprocessing, so it needs inductive embeddings; {transductive} "
            f"{'is' if len(transductive) == 1 else 'are'} transductive (fit on the "
            f"stacked train and test rows). See qbiocode.embeddings.is_transductive."
        )


# ---------------------------------------------------------------------------
# The steps from input folder to embedded split. Each is a function because two
# programs run them: main, and the embedding-cache precompute
# (qbiocode.apps.qprofiler.embedding_cache), which must reproduce main's splits and
# scaling exactly for the features it writes to be the ones a job would have computed.
# ---------------------------------------------------------------------------
def _embedding_cache_dir(args):
    """The directory ``embedding_cache`` names, or None when the run embeds in-process.

    It must be absolute: hydra runs each job from its own output directory, so a relative
    path would name a different directory in every job, and a cache is only useful when
    all the jobs share it.

    Raises:
        ValueError: if the value is not a string, or not an absolute path.
    """
    value = args.get("embedding_cache")
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"embedding_cache is the directory the embedded features are read from, or "
            f"null to compute them in this run; got {value!r}."
        )
    path = os.path.expanduser(value.strip())
    if not os.path.isabs(path):
        raise ValueError(
            f"embedding_cache must be an absolute path; got {value!r}. Hydra runs every "
            f"job from its own output directory, so a relative path would name a "
            f"different directory in each job."
        )
    return path


def _skip_existing_root(args):
    """The directory ``skip_existing`` resolves to, or None when nothing is adopted.

    ``skip_existing: true`` resumes from the other run directories of this config -- the
    siblings of the one hydra is running in. A path names that directory instead, and
    must be absolute for the reason ``embedding_cache`` must be. False (the default)
    recomputes every pass. See :mod:`qbiocode.apps.qprofiler.resume`.

    Raises:
        ValueError: for a relative path, or a value that is neither a flag nor a path
            (:class:`~qbiocode.apps.qprofiler.resume.ResumeError` is a ValueError).
    """
    return resume.resolve_root(args.get("skip_existing"))


def _model_label(name, args):
    """The label ``name``'s results are filed under, which is the ``model`` column.

    ``model_run`` appends ``'_opt'`` to a model it tunes: every classical model under
    ``grid_search``, and a quantum model only when ``tune_quantum`` is on as well. The
    rule is duplicated here rather than exported from there because it is the dispatch
    itself (model_run.py, the ``if grid_search:`` branch) -- and ``skip_existing`` has to
    name the same label the earlier run wrote, or it would adopt nothing and silently
    recompute everything.
    """
    from qbiocode.evaluation.model_run import QUANTUM_MODELS

    tuned = bool(args.get("grid_search", False)) and (
        name not in QUANTUM_MODELS or bool(args.get("tune_quantum", False))
    )
    return f"{name}_opt" if tuned else name


def _model_labels(name, args):
    """EVERY label ``name``'s results are filed under: one, except for qpl.

    qpl fits its downstream heads on one projection and writes a row per head,
    ``qpl_opt_catboost``, ``qpl_opt_tabpfn``, ... -- never a bare ``qpl_opt``. Resuming on
    :func:`_model_label` alone looked for that bare label, found nothing, and recomputed
    every split of every qpl job, so a qpl job killed at the queue's wall restarted from
    split 1 and hit the same wall again. The head list is the one compute_qpl will run:
    ``qpl_args.classical_models``, else its default.
    """
    base = _model_label(name, args)
    if name != "qpl":
        return [base]
    # compute_qpl's own resolver, so this names exactly the heads it will run: its
    # default list for None, a bare string as one head, an OmegaConf ListConfig as a list.
    from qbiocode.learning.compute_qpl import _resolve_heads

    heads = _resolve_heads((args.get("qpl_args") or {}).get("classical_models"))
    return [f"{base}_{head}" for head in heads]


@contextlib.contextmanager
def _only_models(args, names):
    """Run the block with ``args['model']`` cut down to ``names``, then put it back.

    ``model_run`` reads the list from the config rather than taking it as an argument, so
    this is how a resumed pass fits only the models no earlier run holds. Assigning to a
    key that already exists is allowed even under hydra's struct mode, and the loop is
    single-threaded, so the swap cannot be seen by anything but the call it wraps.
    """
    previous = list(args["model"])
    if list(names) == previous:
        # Nothing was adopted, which is every pass of a run without skip_existing. Left
        # untouched rather than reassigned, so the common path does not put a plain list
        # where hydra had a ListConfig.
        yield
        return
    args["model"] = list(names)
    try:
        yield
    finally:
        args["model"] = previous


def _input_folder(args):
    """The directory ``folder_path`` resolves to.

    Raises:
        ValueError: if it resolves to no directory, naming where it was looked for.
    """
    # Normalize path separators for cross-platform compatibility
    folder_path = args['folder_path'].replace('/', os.sep).replace('\\', os.sep)
    path_to_input = _resolve_input_folder(folder_path)
    if path_to_input is None:
        raise ValueError(
            f"folder_path {args['folder_path']!r} is not a directory. It was looked "
            f"for relative to the current directory ({os.getcwd()!r}), relative to "
            f"the derived checkout root ({dir_home!r}), and under every parent of "
            f"the current directory. Give an absolute path, or run from a directory "
            f"from which the relative path resolves."
        )
    return path_to_input


def _input_files(args, path_to_input):
    """The input datasets in ``path_to_input`` that ``file_dataset`` selects, in run order.

    Every format :data:`qbiocode.utils.dataset_io.SUPPORTED_SUFFIXES` lists is
    discoverable, so a folder of ``.parquet`` files is found exactly as a folder of
    ``.csv`` files is. Discovery and reading consult that one list, which is what keeps a
    file from being readable but invisible (a run that succeeds and profiles nothing).

    Raises:
        ValueError: if it selects none.
    """
    available = dataset_io.dataset_files(path_to_input)
    if args['file_dataset'] == 'ALL':
        input_files = available
    else:
        # A single name given as a string (qprofiler_batchmode, a command-line override)
        # is matched exactly. `file in <str>` was a substring test, so 'art.csv' was also
        # run by a job that named 'heart.csv'.
        wanted = args['file_dataset']
        if isinstance(wanted, str):
            wanted = [wanted]
        input_files = [file for file in available if file in wanted]
    if not input_files:
        # Previously this produced a successful run with no output whatsoever,
        # which reads exactly like a run whose models all silently failed.
        selector = (
            f"every {dataset_io.describe_supported()} file" if args['file_dataset'] == 'ALL'
            else f"file_dataset={args['file_dataset']!r}"
        )
        raise ValueError(
            f"No input datasets matched {selector} in {path_to_input!r}. "
            f"Directory contents: {sorted(os.listdir(path_to_input))[:10]}"
        )
    return sorted(input_files)


def _read_dataset(path, args, log=None):
    """``(X, y, y_encoded)`` from one input dataset: the features, the label column as
    read, and the labels ordinal-encoded to ``0 .. k-1``. The label is the last column.

    The file is read by :func:`qbiocode.utils.dataset_io.read_table`, which selects a
    reader from the extension (``.csv`` or ``.parquet``) and normalises the result, so
    everything below this line -- feature and label selection, encoding, and every
    downstream stage -- is format-independent and unchanged.
    """
    rawdata = dataset_io.read_table(path, args=args)
    if args.get('index_col', False) and log is not None:
        log.info(f"Loaded dataset with row names from first column")

    X = rawdata.iloc[:, :-1].to_numpy()
    y = rawdata.iloc[:,-1:].to_numpy()
    y_encoded = feature_encoding(y, feature_encoding='OrdinalEncoder')
    y_encoded = y_encoded.reshape(-1)
    y_encoded = y_encoded.astype(int)
    return X, y, y_encoded


def _is_stratified(args):
    """Whether the splits are stratified on the label.

    ``stratify`` can be ``['y']``, ``['Y']``, or an empty list / None for no
    stratification.
    """
    use_stratify = args.get('stratify', [])
    return bool(use_stratify and len(use_stratify) > 0)


def _split_seed(args, iter):
    """The ``random_state`` of split ``iter`` (1-based) -- of its train/test split and of
    its embedding alike.

    Distinct-but-reproducible split per iteration: random_state = seed + iter makes every
    split different from the others, yet deterministic across reruns and independent of
    any other RNG consumers (embeddings etc.) that run before it.

    Under ``split_mode: manifest`` the split comes from the manifest and this is only the
    embedding's seed (``embed_seed``), with ``iter`` the global iteration. Both stages of
    a pass, the tuning stage and the final one, embed with it.
    """
    split_seed = args['seed'] + iter
    return split_seed


def _feature_selection(args):
    """The run's validated ``feature_selection`` block.

    One function for both consumers, as :func:`_embedding_settings` is for the
    embedding: :func:`_split_and_scale` selects with it and the cache spec records it.
    """
    from qbiocode.apps.qprofiler import feature_selection as fsel

    return fsel.normalise_config(args.get("feature_selection", None))


def _split_and_scale(X, y_encoded, args, iter, scaler_name, split=None, stage="final"):
    """Split ``iter`` of one dataset, feature-selected and scaled.

    Returns ``(X_train, X_test, y_train, y_test, train_idx, test_idx, selected)``.
    ``selected`` is the column indices ``feature_selection`` kept, or None when it is
    off -- the caller records them, because they differ per (split, stage) and cannot be
    recovered from the config alone.

    Feature selection runs FIRST, on the raw values, for the reason given in
    :mod:`qbiocode.apps.qprofiler.feature_selection`: the default scaling is
    MinMaxScaler, which divides each column by its own range and so destroys the
    variance ranking a selector reads. It is fitted on the first side only, exactly as
    the scaler below is, so a test or validation row never influences which columns the
    models see.

    ``train_idx`` and ``test_idx`` are
    the rows of ``X`` on each side, which is how a cached embedding is checked to belong
    to this split. They are passed through ``train_test_split`` as a third array, and that
    does not move any row: its permutation depends only on the row count, the labels
    (when stratified) and the seed, and each array is then indexed with it.

    With ``split`` (a manifest's :class:`~qbiocode.apps.qprofiler.split_manifest.OuterSplit`)
    the rows are the manifest's, in sorted order, and nothing is drawn: ``stage='final'``
    gives the outer training fold and the test fold, ``stage='tune'`` the fit rows and
    the validation rows of that training fold. Either way the scaler is fitted on the
    first side only, so a validation row never informs the features a trial is fit on.
    """
    if split is None:
        X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
            X, y_encoded, np.arange(len(y_encoded)),
            stratify=y_encoded if _is_stratified(args) else None,
            test_size=args['test_size'],
            random_state=_split_seed(args, iter),
        )
    else:
        if stage == "final":
            train_idx, test_idx = split.train_idx, split.test_idx
        elif stage == "tune":
            train_idx, test_idx = split.fit_idx, split.val_idx
        else:
            raise ValueError(f"stage must be 'final' or 'tune'; got {stage!r}")
        train_idx = np.sort(np.asarray(train_idx, dtype=np.int64))
        test_idx = np.sort(np.asarray(test_idx, dtype=np.int64))
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
    # Select features BEFORE scaling: fit the selector on TRAIN, apply to TEST. Order
    # matters -- see the module docstring of feature_selection. Off by default, in which
    # case this returns the arrays untouched.
    from qbiocode.apps.qprofiler import feature_selection as fsel

    X_train, X_test, selected = fsel.select_features(
        X_train, X_test, _feature_selection(args)
    )
    # Scale the features: fit one scaler on TRAIN and apply it to TEST (never fit a
    # separate scaler on the test set -- that would use test-set statistics).
    if scaler_name != 'None':
        X_train, X_test = scale_train_test(X_train, X_test, scaling=scaler_name)
    return X_train, X_test, y_train, y_test, train_idx, test_idx, selected


def _data_key(file, embed, n_components, iter):
    """The name of one (dataset, embedding, split) pass, which every cache it feeds uses
    as its key: projections, kernel dumps, tuned parameters and the embedding cache."""
    # os.path.splitext, not re.sub(r'\..*'): that regex truncated at the
    # FIRST dot, so any dataset whose name carries a decimal parameter lost
    # everything after it and collapsed onto a shared key. Two pairs in the
    # curated 84-dataset corpus collide that way --
    # GAMETES_Epistasis_2_Way_20atts_0.1H vs _0.4H, and
    # GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_50 vs _75 -- and since the
    # colliding members share (n=1600, p=20), the row-count and width checks in
    # compute_pqk/compute_qpl cannot tell them apart. The second dataset of each
    # pair was scored on the first one's cached projections, without a warning,
    # and the parameter that differs between them is the one that sets the
    # difficulty the comparison is meant to measure.
    return '_'.join( [os.path.splitext( file )[0], embed, str(n_components), str(iter)])


def _embedding_settings(args):
    """Everything an embedding is given apart from the data and the seed.

    :func:`_embed` splats this straight into
    :func:`~qbiocode.embeddings.embed.get_embeddings`, which takes no ``**kwargs``, so
    every key here must be one of its parameters. A setting that belongs in the cache
    spec but is NOT an argument of the embedding goes in :func:`_spec_settings`.
    """
    return {
        "n_neighbors": args.get("n_neighbors", 30),
        "n_components": args["n_components"],
        "method": None,
        "quvine_args": args.get("quvine_args", {}),
    }


def _spec_settings(args):
    """Everything the embedding cache spec records beyond :func:`_embedding_settings`.

    What a cached file depends on is a superset of what the embedding is called with: a
    fold-specific feature selection changes the matrix the embedding is fitted on
    without changing any argument passed to it. Two runs differing only in
    ``feature_selection`` must not share a file, and they would if the spec were built
    from the embedding's arguments alone.

    Kept separate from :func:`_embedding_settings` because that dict is splatted into
    ``get_embeddings``, which accepts no unknown keyword.

    The key is OMITTED when no selection is configured, rather than recorded as
    ``method: 'none'``. That is what keeps an existing cache valid: a run that selects
    nothing produces exactly the spec it produced before this stage existed, so the
    171-dataset cache already on disk still serves it. Adding the key unconditionally
    would change every spec and silently invalidate every cached file, for a setting
    that by definition did not touch the data.
    """
    selection = _feature_selection(args)
    if selection["method"] == "none":
        return {}
    return {"feature_selection": selection}


def _embed(embed, X_train, X_test, args, split_seed):
    """Embed one split in this process: ``(X_train_emb, X_test_emb)``."""
    return get_embeddings(
        embed, X_train, X_test,
        **_embedding_settings(args),
        # Seeded by the split, like train_test_split. Unseeded, UMAP read numpy's
        # global stream -- which a model run in this process (n_jobs: 1, one model per
        # config) re-seeds and advances -- and ran numba-parallel SGD, which is not
        # reproducible even from a fixed stream. Two jobs of one (dataset, embedding)
        # but different models therefore scored those models on DIFFERENT features
        # from the second split on, and nothing failed to say so.
        #
        # The seed makes repeat runs on the same CPU type identical. It does not make
        # runs on different CPU types agree: numba compiles UMAP for the host's
        # instruction set, and SGD amplifies the last-bit differences. On the 2026
        # pilot the UMAP jobs fell into three groups by host type, and the groups
        # computed different features on every split. Jobs that must see the same
        # features read them from embedding_cache instead.
        random_state=split_seed,
    )


def _dataset_manifest(args, dataset_path, n_rows, y_encoded, dataset_sha256=None):
    """The verified split manifest of one dataset CSV, under ``split_mode: manifest``.

    The CSV must be byte for byte the file the manifest was computed from, hold as many
    rows as it indexes, and keep both classes on every fit, validation and test side.
    ``splits`` must name iterations the manifest has.

    Raises:
        ManifestError: if the dataset has no manifest in ``split_dir``, or does not match it.
    """
    path = split_manifest.manifest_path(_split_dir(args), dataset_path)
    if not path.is_file():
        raise split_manifest.ManifestError(
            f"{os.path.basename(dataset_path)} has no split manifest: {path} does not "
            f"exist. split_mode: manifest runs only datasets whose splits were frozen "
            f"with benchmark/make_splits.py."
        )
    manifest = split_manifest.load_manifest(path)
    split_manifest.verify_dataset(
        manifest,
        dataset_file=dataset_path,
        sha256=dataset_sha256 or emb_cache.file_sha256(dataset_path),
        n_rows=n_rows,
        y=y_encoded,
    )
    manifest.select(_split_selection(args))
    return manifest


def _host_fields():
    """The HOST_COLUMNS of every row this process writes: UMAP, tabpfn and vqc results
    vary with the CPU type, so a row records where it was computed."""
    return {
        "host": socket.gethostname(),
        "cpu_model": emb_cache._cpu_model() or "",
        "lsf_jobid": os.environ.get("LSB_JOBID", ""),
    }


def _protocol_fields(manifest, split, args, embed_seed, host_fields):
    """The PROTOCOL_COLUMNS of one manifest-mode pass, in their contract order."""
    fields = {
        **manifest.row_fields(split),
        "seed": args["seed"],
        "q_seed": args["q_seed"],
        "embed_seed": int(embed_seed),
        **host_fields,
    }
    return {column: fields[column] for column in protocol.PROTOCOL_COLUMNS}


def _pass_features(cache_dir, cache_key, spec, embed, X_a, X_b, idx_a, idx_b, args, seed):
    """``(A_emb, B_emb, source)``: one stage of a pass embedded, from the cache or here.

    Every embedding but 'none' is read from ``embedding_cache`` when it is set, checked
    against ``spec`` and the rows on each side; otherwise it is computed in this process.
    """
    if cache_dir and embed != 'none':
        A_emb, B_emb = emb_cache.load(cache_dir, cache_key, spec, idx_a, idx_b)
        return A_emb, B_emb, f"read from {emb_cache.cache_file(cache_dir, cache_key)}"
    A_emb, B_emb = _embed(embed, X_a, X_b, args, seed)
    return A_emb, B_emb, "computed in this run"


def _write_frame_atomic(frame, path):
    """Write ``frame`` to the CSV ``path`` through a temporary file and a rename, so a
    reader (or a job killed mid-write) never leaves a partial sidecar in place."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{socket.gethostname()}.{os.getpid()}.tmp"
    try:
        with open(tmp, 'w', encoding='utf-8', newline='') as handle:
            frame.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _write_sidecars(summary, test_idx, data_key, selected=None, selected_tune=None):
    """The per-pass sidecars of manifest mode, under the run directory.

    ``oof/<data_key>.csv`` holds every model's outer-test predictions with their row ids,
    ``trials/<data_key>.csv`` every tuning trial of every model,
    ``val_predictions/<data_key>.csv`` each trial's validation predictions, and
    ``selected_features/<data_key>.csv`` the columns a configured feature selection kept
    at each stage (see :mod:`qbiocode.evaluation.protocol` for the columns).

    ``selected``/``selected_tune`` are the final- and tuning-stage selections, as
    :func:`_split_and_scale` returned them. Both None (no selection configured) still
    writes the file, empty with its header, so a pass's sidecar set does not depend on
    the config -- a reader that finds no rows learns "nothing was selected" rather than
    having to distinguish a missing file from a missing stage.
    """
    import pandas as pd

    trials, val_predictions = protocol.trial_frames(summary, data_key)
    features = pd.concat(
        [protocol.selected_features_frame(selected, data_key, "final"),
         protocol.selected_features_frame(selected_tune, data_key, "tune")],
        ignore_index=True,
    )
    for directory, frame in (
        (protocol.OOF_DIR, protocol.oof_frame(summary, test_idx, data_key)),
        (protocol.TRIALS_DIR, trials),
        (protocol.VAL_PREDICTIONS_DIR, val_predictions),
        (protocol.SELECTED_FEATURES_DIR, features),
    ):
        _write_frame_atomic(frame, os.path.join(directory, f"{data_key}.csv"))


#: The sidecar directories of one manifest-mode pass, in the order ``_write_sidecars``
#: writes them. ``resume.carry_sidecars`` copies an adopted model's rows into the same three.
#: SELECTED_FEATURES_DIR is deliberately NOT here. resume.carry_sidecars copies rows
#: whose 'model' column names an adopted model, and a selected-features row has no
#: model: the selection belongs to the pass, not to any one arm. Listing it would
#: match nothing and silently drop the record. A resumed pass re-derives the same
#: selection from the same training rows and rewrites the file whole, so nothing is
#: lost -- see the spec's feature_selection block, which is what makes the two agree.
_SIDECAR_DIRS = (protocol.OOF_DIR, protocol.TRIALS_DIR, protocol.VAL_PREDICTIONS_DIR)


def _append_summary(summary, path='results.pkl'):
    """Append one pass's summary to ``results.pkl``.

    Dumped to a temporary file and renamed into place rather than opened 'wb' over the
    live one. This is a read-modify-write of the WHOLE history -- every pass loads the
    accumulated list, appends one summary, and writes all of it back -- so 'wb' truncated
    the only copy of every previous pass before writing the new one. A job killed inside
    that window (an LSF wall kill, an OOM, a Ctrl-C) therefore lost not the pass in flight
    but the entire dataset's history, and left a half-written pickle whose ``pickle.load``
    raises UnpicklingError rather than the FileNotFoundError the read below is written to
    tolerate. The window is small but it is entered once per pass, and the wall kill is
    exactly the failure a long run is sized against. ``os.replace`` is atomic within a
    filesystem, so a reader sees either the previous complete pickle or the new one;
    ``ModelResults.csv`` needs no such care because it is appended to, never rewritten.
    """
    try:
        with open(path, "rb") as pklfile:
            results = pickle.load(pklfile)
    except FileNotFoundError:
        results = []
    results.append(summary)
    tmp = f"{path}.tmp"
    with open(tmp, 'wb') as pklfile:
        pickle.dump(results, pklfile)
        pklfile.flush()
        os.fsync(pklfile.fileno())
    os.replace(tmp, path)


def _adopt_cells(adopted, data_key, dataset, embed, iteration, manifest_mode, log):
    """Write the cells of one pass that an earlier run already computed.

    The sidecar rows go first and the result rows second, in the order a computed pass
    writes them, so a pass whose rows are on disk always has its predictions and trials
    there as well.

    Args:
        adopted: {model label: (the earlier row, the ModelResults.csv it came from)}.
        data_key: the pass's data_key, which names its sidecar files.
        dataset, embed, iteration: the pass, for the ``adopted.csv`` provenance rows.
        manifest_mode: whether the run writes sidecars at all (internal mode writes none).
        log: logger.
    """
    sources = {label: os.path.dirname(source) for label, (_, source) in adopted.items()}
    if manifest_mode:
        carried = resume.carry_sidecars(sources, data_key, adopted, _SIDECAR_DIRS)
        if carried:
            log.info(
                f"{data_key}: carried over "
                + ", ".join(f"{rows} {name} rows" for name, rows in sorted(carried.items()))
            )
    for label in sorted(adopted):
        _append_model_row('ModelResults.csv', adopted[label][0])
    resume.record_adopted([
        {"Dataset": dataset, "embeddings": embed, "iteration": iteration,
         "model": label, "source_run_dir": sources[label]}
        for label in sorted(adopted)
    ])


# Begin the main function and instatiate Hydra class
# config_path=None allows --config-dir to work properly
def _append_model_row(path, row):
    """Append one model's result row to ``path``, widening the file if it has to.

    ``ModelResults.csv`` is written incrementally -- one row per model, as each model
    finishes -- so that a run interrupted half way still leaves usable output. The
    obvious way to do that, ``csv.writer`` plus a header written when the file is
    empty, is wrong as soon as two models contribute different keys, and QProfiler has
    two that routinely do: a *tuned* classical model reports ``BestParams_Tuned`` while
    an *untuned* one reports ``Model_Parameters``, and ``grid_search: True`` with
    ``tune_quantum: False`` -- the natural way to run a sweep, since a quantum fit per
    trial is expensive -- puts both in the same run.

    The result was a file whose header was narrower than its later rows, which
    ``pandas.read_csv`` refuses outright::

        ParserError: Expected 150 fields in line 7, saw 151

    so nothing downstream could read the results at all. Writing through
    :class:`csv.DictWriter` against the header already on disk fixes that: a row that
    introduces new columns rewrites the file with the union header and pads the earlier
    rows, and a row missing a column writes an empty cell there rather than shifting
    every later value left by one.

    Widening rewrites the file, which is ``O(rows)``, but it happens at most once per
    distinct key set -- in practice once, when the first untuned model follows a tuned
    one -- so the cost does not grow with the length of the run.

    Args:
        path (str): Path to the CSV. Created with a header if absent or empty.
        row (dict): Column name -> value for exactly one model on one
            (dataset, iteration, embedding).
    """
    header = None
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, newline='') as csvfile:
            header = next(csv.reader(csvfile), None)

    if header is None:
        with open(path, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=list(row), restval='')
            writer.writeheader()
            writer.writerow(row)
        return

    added = [name for name in row if name not in header]
    if not added:
        # restval covers a row that is MISSING a column the header has, which is the
        # other half of the same problem: without it, csv.writer would emit the row's
        # values positionally and silently misalign every column after the gap.
        with open(path, 'a', newline='') as csvfile:
            csv.DictWriter(csvfile, fieldnames=header, restval='').writerow(row)
        return

    with open(path, newline='') as csvfile:
        existing = list(csv.DictReader(csvfile))
    with open(path, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=header + added, restval='')
        writer.writeheader()
        writer.writerows(existing)
        writer.writerow(row)


@hydra.main(config_path=None, config_name='config', version_base='1.1')
def main(args):
    """
    Main function to run the qprofiler. It initializes logging, sets up the environment, and processes datasets.
    The function reads datasets from the specified folder, applies feature encoding, splits the data into training and test sets,
    applies scaling and embeddings, and evaluates the models using various quantum machine learning methods.
    It logs the results and saves them in a structured format for further analysis. 
    The function also handles parallel processing of multiple machine learning methods and datasets.

    Args:
        args (dict): Configuration parameters for the profiler, including dataset paths, model parameters, and evaluation settings.

    Returns:
        None
    """
    beg_time = time.time() 
    log = logging.getLogger(__name__)
    log.info(f"Main program initiated")
    # Validate before touching args, not after. These three log lines used to sit
    # above this call and indexed 'n_jobs', 'model' and 'backend' directly, so a
    # config missing any of them died with a bare KeyError raised from a logging
    # statement -- the exact "error attributed to the wrong thing" that
    # _validate_config exists to replace, and it reported one missing key where
    # the validator reports all of them at once.
    # Before _validate_config, which requires 'model': with the two-list form that key
    # does not exist in the YAML at all and is derived here.
    _resolve_model_lists(args, log)
    # Must precede every consumer of args['backend'], not just get_backend_session.
    _resolve_backend_alias(args, log)
    scaler_name = _validate_config(args, log)

    # Authorise TabPFN's weight download before any worker starts, if the model was asked
    # for. The token has to reach the estimator as $TABPFN_TOKEN, and setting it here puts
    # it in the environment that joblib's workers inherit -- doing it inside the worker
    # would mean reading the credentials file once per model per split. Only the *source*
    # is logged; the token itself is never written to the log, which is committed into
    # results directories and pasted into issues.
    if "tabpfn" in args["model"]:
        from qbiocode.learning.compute_tabpfn import (
            TABPFN_DEFAULT_VERSION,
            tabpfn_versions_requiring_token,
        )
        from qbiocode.utils.tabpfn_account import load_tabpfn_token

        source = load_tabpfn_token(args)
        # Only the restricted checkpoints need one. Warning whenever a token is merely
        # absent announced a failure that was not going to happen on every job of the
        # first pilot, all of which pin the token-free 'v2'.
        needs_token = tabpfn_versions_requiring_token(args)
        if source:
            log.info(f"TabPFN token {source}")
        elif needs_token:
            log.warning(
                f"'tabpfn' is in the model list and this config selects "
                f"{', '.join(needs_token)}, whose weights need a licence accepted "
                f"against a Prior Labs account, but no API token was found -- so they "
                f"cannot be downloaded and the model will fail. Put the key in "
                f"~/.config/qbiocode/tabpfn.json as {{\"token\": \"...\"}}, set "
                f"tabpfn_json_path in the config, or export TABPFN_TOKEN. Alternatively "
                f"use model_version {TABPFN_DEFAULT_VERSION!r}, which needs neither."
            )
        else:
            log.info(
                f"TabPFN needs no API token here: this config selects only token-free "
                f"weights (default {TABPFN_DEFAULT_VERSION!r}, Apache 2.0 plus "
                f"attribution), which download anonymously and cache locally."
            )

    log.info(f"The number of ML methods being parallelized is {min(args['n_jobs'], len(args['model']))}")
    log.info(f"Chosen backend for quantum algorithms is: {args['backend']}")
    path_to_input = _input_folder(args)
    log.info(f"Reading datasets from {path_to_input}")
    input_files = _input_files(args, path_to_input)
    # Set: every embedding but 'none' is read from here, and none is computed in this
    # run. See embedding_cache.py for why, and for how the files are written.
    cache_dir = _embedding_cache_dir(args)
    split_mode = _split_mode(args)
    if split_mode == "manifest":
        log.info(
            f"Outer splits read from the manifests in {_split_dir(args)} "
            f"(splits: {_split_selection(args)})"
        )
    if cache_dir:
        log.info(f"Embedded features are read from embedding_cache {cache_dir}")
    if cache_dir or split_mode == "manifest":
        # Every cached embedding the run reads, for every dataset, is checked before
        # anything is fitted, and so is every dataset's manifest. A run whose cache is
        # missing a file, or holds one written under other settings, or whose dataset
        # no longer matches its frozen splits, stops here, not hours in at the dataset
        # or split that first needs it.
        entries = []
        for name in input_files:
            path = os.path.join(path_to_input, name)
            X_raw, _, y_raw = _read_dataset(path, args)
            sha256 = emb_cache.file_sha256(path)
            manifest = None
            if split_mode == "manifest":
                manifest = _dataset_manifest(args, path, len(X_raw), y_raw, sha256)
            if cache_dir:
                entries += emb_cache.plan(
                    name, sha256, X_raw.shape[1], args, scaler_name, manifest=manifest
                )
        if cache_dir:
            emb_cache.require(cache_dir, entries)
    host_fields = _host_fields() if split_mode == "manifest" else None

    # Every (embedding, split, model) cell an earlier run of this config already holds.
    # Read once, before anything is fitted, and from the OTHER run directories only: this
    # one holds nothing yet, and reading it would make the index grow as the run writes to
    # it. A root that does not exist is the normal first run, not an error.
    skip_root = _skip_existing_root(args)
    completed = resume.scan(skip_root, exclude=[os.getcwd()]) if skip_root else resume.CompletedResults()
    if skip_root:
        log.info(
            f"skip_existing: {len(completed)} result row(s) found in "
            f"{len(completed.sources)} earlier run(s) under {skip_root}; the "
            f"(embedding, split, model) cells they cover will not be recomputed. Rows "
            f"computed from other dataset bytes or other frozen splits are refused per "
            f"pass below, not adopted."
        )

    # need to populate raw data evaluation for each file, so start an empty list
    appended_raw_data_eval = []
    
    # start looping over datasets
    # start count
    file_count = 0 
    for file in input_files:
        print(f"Processing file: {file}")
        # this is where the seed needs to be set so the splits are consistent
        np.random.seed(args['seed'])
        algorithm_globals.random_seed = args['q_seed']

        dataset_start_time = time.time()
        summary = {}
        model_results = {}
        summary.update({'Dataset':file})
        model_results.update({'Dataset':file})

        dataset_path = os.path.join(path_to_input, file)
        X, y, y_encoded = _read_dataset(dataset_path, args, log)
        y_map = dict(zip(y_encoded.astype(str), y.tolist()))
        summary.update({'label_mapping': y_map})
        
        # Binary classification is a hard requirement, not a preference.
        #
        # This used to warn and continue, calling multi-class support "experimental". It is
        # not experimental, it is absent: `modeleval` scores every model with
        # `roc_auc_score(y_test, y_predicted)` and passes no `multi_class`, so any dataset
        # with more than two classes raised
        #
        #     ValueError: multi_class must be in ('ovo', 'ovr')
        #
        # several hundred lines later, from inside the metrics helper, after the embeddings
        # had been computed and the models fitted. The warning therefore bought nothing: it
        # invited the user to proceed into a failure that was certain, and then reported it
        # against a parameter name they had never heard of. Refusing here names the dataset,
        # the class count, and the fact that this is a boundary rather than a bug.
        n_classes = len(np.unique(y_encoded))
        if n_classes != 2:
            raise ValueError(
                f"Dataset {file!r} has {n_classes} classes, and QProfiler supports binary "
                f"classification only. Its label mapping is {y_map}.\n\n"
                f"This is a boundary of the tool rather than a defect: every model is scored "
                f"through qbiocode.evaluation.modeleval, whose AUC calculation is binary-only, "
                f"so a multi-class run cannot produce a result no matter which models are "
                f"selected. Continuing would fail later, after the embeddings and fits had "
                f"already been computed.\n\n"
                f"To proceed, either restrict the dataset to two classes (a one-vs-rest or "
                f"one-vs-one split of the labels above), or drop it from 'file_dataset'."
            )

        # Hashed again rather than kept from the check above: a file edited since then
        # no longer matches the specs it was checked against, and emb_cache.load refuses it.
        # Under split_mode: manifest it is hashed whatever the cache, and checked against
        # the manifest again for the same reason.
        manifest = None
        if cache_dir or split_mode == "manifest":
            dataset_sha256 = emb_cache.file_sha256(dataset_path)
        if split_mode == "manifest":
            manifest = _dataset_manifest(args, dataset_path, len(X), y_encoded, dataset_sha256)

        # What an adopted row must agree with, checked per dataset because the index is
        # read once for all of them. In manifest mode that is the dataset bytes and the
        # frozen splits the earlier run computed from, which is the one disagreement that
        # would put two different experiments in one results table. Internal-mode rows
        # carry neither column, so there is nothing to compare and the resume rests on
        # the config name alone (see resume.py, "What it does NOT check").
        adopt_require = resume.provenance_require(
            manifest,
            dataset_sha256 if (cache_dir or split_mode == "manifest") else None,
        )
        # Model name -> the label its results are filed under. Built from the WHOLE list,
        # before _only_models narrows it for a resumed pass.
        model_labels = {name: _model_labels(name, args) for name in args['model']}

        # LOCAL PATCH (tcgameth1, 2026-11-23): QBC_SKIP_RAW_EVAL=1 skips the raw-data
        # evaluation. At p ~ 350K it builds several p x p matrices (TBs), so it is computed
        # separately on a large-memory host (work/raw_eval_ts02.py) with the same call.
        # Unset, behaviour is unchanged.
        if os.environ.get("QBC_SKIP_RAW_EVAL") == "1":
            log.info("QBC_SKIP_RAW_EVAL=1: raw-data evaluation skipped; RawDataEvaluation.csv not written")
        else:
            # call and run evaluation functions
            df_dataset = pd.DataFrame(X)
            raw_data_eval = evaluate(df_dataset, y_encoded, file)
            appended_raw_data_eval.append(raw_data_eval)

            # create csv file storing the evaluation of the raw, unembedded data
            all_raw_data_evaluation = pd.concat(appended_raw_data_eval)
            all_raw_data_evaluation.to_csv('RawDataEvaluation.csv', index=False)
        
        # log info
        log.info(f"Started processing data set {file}")
        log.info(f"Dataset has {n_classes} classes: {np.unique(y_encoded).tolist()}")
        
        # The passes over this dataset: (global iteration, manifest split or None).
        # Internal mode draws iterations 1..iter itself; manifest mode runs the outer
        # splits `splits` selects, keeping their global iteration as the pass's number.
        if manifest is None:
            passes = [(it, None) for it in range(1, args['iter'] + 1)]
        else:
            passes = [(split.iteration, split) for split in manifest.select(_split_selection(args))]
        first_pass = True
        for iter, split in passes:
        ## run all this in a loop N_times, while leaving the seed fixed above. The train_test_split will change at each iteration, but will be based on the seed.
            # track iteration time
            iter_start_time = time.time()

            split_seed = _split_seed(args, iter)
            X_train, X_test, y_train, y_test, train_idx, test_idx, selected = \
                _split_and_scale(X, y_encoded, args, iter, scaler_name, split=split)
            if split is None:
                log.info(
                    f"Begin processing iteration (split) {iter} of {args['iter']} "
                    + ("with stratified sampling" if _is_stratified(args) else "without stratification")
                )
            else:
                # The tuning stage of this split: the scaler (and below, the embedding)
                # fitted on the fit rows alone, applied to the validation rows.
                X_fit, X_val, y_fit, y_val, fit_idx, val_idx, selected_tune = \
                    _split_and_scale(X, y_encoded, args, iter, scaler_name,
                                     split=split, stage="tune")
                pass_fields = _protocol_fields(manifest, split, args, split_seed, host_fields)
                log.info(
                    f"Begin processing iteration (split) {iter} (repeat {split.repeat}, "
                    f"fold {split.fold}) of {len(passes)} selected from the manifest: "
                    f"{split.n_fit} fit + {split.n_val} validation + {split.n_test} test rows"
                )

            # Skip feature reduction on a dataset too narrow to justify it.
            #
            # Resolved per split rather than once per dataset because it reads
            # X_train.shape[1] -- the width the embedding would actually be fitted on.
            # That equals the file's feature count today, but deriving it from the array
            # in hand is what keeps this correct if a future step drops a column.
            effective_embeddings, skipped_embeddings = resolve_embeddings(
                args['embeddings'],
                X_train.shape[1],
                min_features=args.get(
                    'embedding_min_features', DEFAULT_EMBEDDING_MIN_FEATURES
                ),
            )
            if skipped_embeddings and first_pass:
                # Once per dataset, not once per split: the decision cannot change
                # between splits of one file, and repeating it `iter` times reads like
                # a recurring problem rather than a stated policy.
                log.warning(
                    f"{file}: {X_train.shape[1]} features is not more than "
                    f"embedding_min_features="
                    f"{args.get('embedding_min_features', DEFAULT_EMBEDDING_MIN_FEATURES)}, "
                    f"so {skipped_embeddings} will NOT be applied and the models run on "
                    f"the unreduced features instead. Below that width a reduction costs "
                    f"information without buying anything -- these models encode one "
                    f"qubit per feature and handle this many directly. To embed anyway, "
                    f"set embedding_min_features: 0 in the config."
                )

            # Embed the training data and test data separately
            for embed in effective_embeddings:
                if embed == 'none':
                    log.info(f"No feature reduction (embedding) applied in this iteration")
                else:
                    log.info(f"Feature reduction (embedding) applied with {embed}")
                data_key = _data_key(file, embed, args["n_components"], iter)

                # skip_existing: the cells of this pass an earlier run already holds, and
                # the models that are therefore left to fit. Decided before the features
                # are read and before the complexity measures are recomputed, so a pass
                # that is already complete costs one dictionary lookup per model.
                adopted = {}
                remaining = []
                for name, labels in model_labels.items():
                    # A model is adopted only when EVERY row it writes is on disk and
                    # accepted. qpl's heads come out of one fit on one projection, so a
                    # pass holding some heads and not others cannot be completed by
                    # fitting the missing one alone -- it is refitted whole.
                    found = {}
                    for label in labels:
                        row, csv_path = completed.get(file, embed, iter, label)
                        if row is None:
                            break
                        # A row the provenance check rejects is NAMED, not dropped
                        # quietly: a resume that silently declines to adopt looks exactly
                        # like one with nothing to adopt, and the difference is whether
                        # the dataset or its frozen splits changed under the run.
                        reason = resume.refused(row, adopt_require)
                        if reason:
                            log.warning(
                                f"{data_key}: skip_existing will NOT adopt {label} -- "
                                f"{reason} (in {csv_path}). It is being recomputed."
                            )
                            break
                        found[label] = (row, csv_path)
                    if len(found) == len(labels):
                        adopted.update(found)
                    else:
                        if found:
                            log.info(
                                f"{data_key}: skip_existing holds {sorted(found)} but not "
                                f"{sorted(set(labels) - set(found))}; {name} writes them "
                                f"from one fit, so it is refitted whole"
                            )
                        remaining.append(name)
                if adopted:
                    log.info(
                        f"{data_key}: skip_existing adopts {sorted(adopted)} from "
                        f"{sorted({os.path.dirname(src) for _, src in adopted.values()})}; "
                        f"{remaining if remaining else 'nothing'} left to fit"
                    )
                if not remaining:
                    # The whole pass is already on disk: no embedding is read, no
                    # complexity measures are recomputed and no model is fitted. Its
                    # summary comes from the earlier run so this run's results.pkl is as
                    # complete as its ModelResults.csv.
                    _adopt_cells(adopted, data_key, file, embed, iter,
                                 split is not None, log)
                    # From whichever earlier run supplied most of the pass: its summary is
                    # the one that describes the models now in this run's rows. Several
                    # runs only contribute to one pass when an earlier resume was itself
                    # partial, and then no single summary covers it -- hence "most".
                    carried = None
                    for run_dir, _ in Counter(
                        os.path.dirname(src) for _, src in adopted.values()
                    ).most_common():
                        carried = resume.carry_summary(run_dir, file, embed, iter)
                        if carried is not None:
                            break
                    if carried is not None:
                        _append_summary(carried)
                    else:
                        log.info(f"{data_key}: no earlier run left a results.pkl summary "
                                 f"for this pass, so this run's holds none either; its "
                                 f"rows and sidecars are complete")
                    continue

                X_train_emb, X_test_emb, source = _pass_features(
                    cache_dir,
                    data_key,
                    emb_cache.embedding_spec(
                        args, file, dataset_sha256, embed, iter, scaler_name,
                        manifest=manifest,
                    ) if cache_dir and embed != 'none' else None,
                    embed, X_train, X_test, train_idx, test_idx, args, split_seed,
                )
                run_kwargs = {}
                if split is not None:
                    # The tuning stage's features, embedded from the fit rows alone with
                    # the same seed, so no validation row shapes what a trial is fit on.
                    X_fit_emb, X_val_emb, tune_source = _pass_features(
                        cache_dir,
                        emb_cache.tune_key(data_key),
                        emb_cache.embedding_spec(
                            args, file, dataset_sha256, embed, iter, scaler_name,
                            manifest=manifest, stage="tune",
                        ) if cache_dir and embed != 'none' else None,
                        embed, X_fit, X_val, fit_idx, val_idx, args, split_seed,
                    )
                    log.info(
                        f"Tuning features of {data_key}: {X_fit_emb.shape[1]} columns, "
                        f"sha256 {emb_cache.features_digest(X_fit_emb, X_val_emb)}, {tune_source}"
                    )
                    run_kwargs["validation"] = protocol.ValidationSplit(
                        X_fit_emb, X_val_emb, y_fit, y_val, fit_idx=fit_idx, val_idx=val_idx
                    )
                # The digest is what makes two jobs' features comparable after the fact:
                # jobs that used the same features log the same one.
                log.info(
                    f"Features of {data_key}: {X_train_emb.shape[1]} columns, "
                    f"sha256 {emb_cache.features_digest(X_train_emb, X_test_emb)}, {source}"
                )
                summary.update({'embeddings': embed})
                model_results.update({'embeddings': embed})
                
                # TODO: move PQK here as an embedding?

                # call and run evalution functions again if data is embedded, save outputs in the log file
                df_dataset = pd.DataFrame(X_train_emb)
                evaluate_data = evaluate(df_dataset, y_train, file)
                evaluate_data_listofdict = evaluate_data.to_dict(orient='records')
                evaluate_data_dict = {k: v for d in evaluate_data_listofdict for k, v in d.items()}
                # print(evaluate_data_dict)
                model_results.update(evaluate_data_dict)
                #log.info(f"\nThe characteristics of the embedding train dataset are: \n{evaluate_data}")
                summary.update({'iteration': iter})
                model_results.update({'iteration': iter})
                if split is not None:
                    # The PROTOCOL_COLUMNS: which outer split, from which manifest and
                    # dataset bytes, with which seeds, computed where. Internal mode
                    # writes none of them, so its rows keep their columns.
                    model_results.update(pass_fields)
                # `summary` is created ONCE per dataset (line 396), above both the
                # iteration and the embedding loop, and is only ever updated in place --
                # so any key a pass does not itself write survives from the previous
                # pass. model_run ends in `pd.melt(pd.concat(results)).dropna()`
                # (model_run.py:501), and dropna DELETES a column whose single value is
                # None rather than preserving it. `y_score_<model>` is None for any model
                # that exposed no usable ranking score, so without the clear below such a
                # pass inherits the PREVIOUS pass's y_score array and pairs it with the
                # current pass's y_test -- a post-hoc ROC-AUC or PR-AUC computed from
                # results.pkl would then score one split's probabilities against another
                # split's labels. Silent, and wrong only for the threshold-free metrics,
                # which is precisely why it has to be closed here rather than noticed
                # later.
                #
                # This is the same bug class as the `row_base = dict(model_results)` fix
                # a few lines below, which cured it for ModelResults.csv; the
                # `summary` -> results.pkl side was never fixed. All four per-model
                # prefixes are cleared, not just y_score: that also stops a stale
                # `results_<model>` from being re-written to the CSV under the current
                # pass's iteration and embedding. The trial logs (TRIALS_PREFIX) and the
                # manifest-mode row ids go with them, for the same reason.
                for stale in [
                    key
                    for key in summary
                    if key.startswith(
                        ("results_", "y_test_", "y_predicted_", "y_score_",
                         protocol.TRIALS_PREFIX, *_SPLIT_INDEX_KEYS)
                    )
                ]:
                    del summary[stale]
                # Only the models no earlier run holds. Without skip_existing `remaining`
                # is the whole list and the context manager is a no-op.
                with _only_models(args, remaining):
                    summary.update(model_run(X_train_emb, X_test_emb, y_train, y_test,
                                             data_key, args, **run_kwargs))
                if split is not None:
                    summary.update({
                        'train_idx': train_idx, 'fit_idx': fit_idx,
                        'val_idx': val_idx, 'test_idx': test_idx,
                        **pass_fields,
                    })
                    # Before the CSV rows and results.pkl, so a pass whose rows exist
                    # always has its predictions and trials on disk as well.
                    _write_sidecars(summary, test_idx, data_key,
                                    selected, selected_tune)
                # print(summary)
                # Snapshot the per-(dataset, iteration, embedding) part ONCE, then build
                # each model's row from a fresh copy of it. Merging each model's results
                # into the shared `model_results` instead -- which is what this did --
                # let one model's columns persist into the next model's row: with
                # `grid_search: True` and `tune_quantum: False`, pqk's row carried the
                # preceding model's `BestParams_Tuned` value, so a naive-Bayes
                # `var_smoothing` was reported as pqk's tuned hyperparameters. The rows
                # are independent observations, so they must be built independently.
                row_base = dict(model_results)
                for outerkey, outervalue in summary.items():
                    if outerkey.startswith("results_"):
                        row = {**row_base, **outervalue[0]}
                        if split is not None:
                            # Continuous validation scores of the refit trial, which
                            # fair_selection breaks validation-accuracy ties on.
                            row.update(protocol.validation_tiebreak(
                                summary.get(protocol.TRIALS_PREFIX + outerkey[len("results_"):])))
                        _append_model_row('ModelResults.csv', row)
                # The cells of this pass that were adopted rather than fitted, merged in
                # after the fresh ones -- rows and sidecar rows alike, so the pass is
                # complete whichever models ran here. `summary` (and so results.pkl)
                # describes only the models that did: it is one record per pass naming
                # every model in it, and the earlier run's record of this pass names a
                # different set.
                if adopted:
                    _adopt_cells(adopted, data_key, file, embed, iter,
                                 split is not None, log)
                _append_summary(summary)
            iter_run_time = time.time() - iter_start_time
            first_pass = False
            
        # start logging times
            log.info(f"The run time for iteration (split) {iter} is: {iter_run_time}")
            
        file_count += 1
        dataset_run_time = time.time() - dataset_start_time
        log.info(f"The total run time for data set {file} is: \n{dataset_run_time}")
        log.info(f"Program has processed {file_count} out of {len(input_files)} data sets")
        log.info(f"Program has {len(input_files)-file_count} data sets left to process")
    
    # log total run time of entire job
    total_run_time = time.time() - beg_time
    log.info(f"\nThe total run time of program is: \n{total_run_time}")

if __name__ == "__main__":
    main()

