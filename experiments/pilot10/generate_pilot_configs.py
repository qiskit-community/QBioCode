#!/usr/bin/env python
"""Generate the pilot qprofiler configs.

One YAML per dataset. The three things that vary per dataset are the dataset itself,
the ``backend`` (chosen by qubit count, see BACKEND_RULE) and whether an embedding
applies; everything else is identical across the pilot so that a difference in the
results is a difference between datasets and not between configs.

Run:  python generate_pilot_configs.py        (writes configs/, overwrites)

Two layouts, same experiment:

  --layout combined   (default) configs/pilotNN_<dataset>.yaml: one LSF job per dataset,
                      13 models fanned out over loky, embeddings looped in sequence.
  --layout split      runs/<dataset>/<dataset>_<embedding>_<model>.yaml: one LSF job per
                      (dataset, embedding, model), n_jobs 1. Every key but the model, the
                      embedding, n_jobs and the output paths is identical to the combined
                      config of that dataset (tests/test_pilot_split_contract.py checks
                      this), so the two layouts differ in scheduling and not in science.
                      The pilot's wall clock becomes its single slowest arm instead of
                      n_embeddings x the slowest arm of each dataset. Submit with
                      submit_runs.sh, watch with status.py, merge with collate_results.py.

The split layout is composed: each dataset directory has one _protocol.yaml holding every
key its jobs share -- data, split, seeds, budgets, search spaces, output location -- with
the job keys left ??? (OmegaConf's "must be set"), and each job file is a dozen lines that
pull it in through hydra's defaults list and set just those keys. So a protocol change is
made once per dataset instead of once per job, and a job file says only which job it is.
--self-contained writes every job as one full config instead; the pilot's runs/ was
generated that way. Either way a job composes to the same config, key for key (tested).

Both layouts read their embedded features from one directory, --embedding-cache
(default embeddings/ here), instead of embedding in each job. The submit scripts write
the files first, one per (dataset, embedding, split), so every job of one embedding sees
the same features whichever host runs it.
"""

import argparse
import ast
import math
import os
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(HERE, "configs")
RUNS_DIR = os.path.join(HERE, "runs")

# Pilot defaults. Override with --iter / --test-size / --n-trials-quantum for the
# full benchmark.
ITER_DEFAULT = 5
TEST_SIZE_DEFAULT = 0.20
# Quantum tuning trials. This is the knob that sets the job's wall clock, because
# freeze_quantum_params makes the per-arm cost (n_trials_quantum + iter) fits rather
# than iter x n_trials_quantum -- so at iter=5 the search is ~87% of the work and the
# resamples are the remaining ~13%. Cutting resamples to fit a deadline therefore pays
# almost nothing and costs the t-test its degrees of freedom; cutting trials pays
# almost linearly and costs only search depth. See --n-trials-quantum.
N_TRIALS_QUANTUM_DEFAULT = 32
DATA_ROOT = "/dccstor/cgq4hls/Q/qbc_data"

# ---------------------------------------------------------------------------
# Backend rule, by the number of qubits a quantum model will actually use.
#
# The qubit count equals the feature count, because every feature map in this repo is
# one qubit per feature. So the rule is a rule about feature width:
#
#   <= 13 features  -> statevector_simulator   exact, and cheaper than MPS at every
#                                              width measured up to here
#   14-20 features  -> mps_simulator           a dense statevector stops being
#                                              affordable here; MPS cost is nearly flat
#                                              in width while entanglement stays bounded
#   > 20 features   -> embed to n_components=8, then statevector_simulator
#                                              (8 qubits, so back in the first band)
#
# The 13/14 boundary is MEASURED, and it has moved twice: the rule was first written with
# 10, and the table below put it at 12/13. Per-circuit cost of the real ZZ feature map
# (reps=2, 20 circuits, 1024 shots), statevector vs Aer matrix_product_state:
#
#     q    linear: sv / mps          pairwise: sv / mps        verdict
#    10    0.0077 / 0.0302  (x3.9)   0.0078 / 0.0307  (x3.9)   MPS 4x SLOWER
#    13    0.0414 / 0.0414  (x1.0)   0.0417 / 0.0399  (x1.0)   crossover (at 20 circuits)
#    16    0.3928 / 0.0493  (x0.13)  0.4125 / 0.0492  (x0.12)  MPS 8x faster
#    19    3.9315 / 0.0586  (x0.01)  4.1019 / 0.0589  (x0.01)  MPS 67x faster
#
# MPS is essentially flat in width (0.030 -> 0.059 from 10 to 19 qubits) while the
# statevector grows ~2.5x per qubit past 13. Below the crossover MPS only adds overhead,
# so routing 10-13 qubits to MPS costs ~4x for nothing; at 19 qubits it is the difference
# between 0.06 and 3.93 s/circuit, which is what makes hepatitis runnable at all.
#
# The 13-qubit "crossover" holds only at toy row counts, which is what moved the edge from
# 12 to 13. MPS per-circuit cost grows with the training set (cost_model.MPS_ROW_ALPHA)
# while a statevector does the same FLOPs whatever the data, so a tie at 20 circuits is
# not a tie at pilot scale. On the real qsvc path at 13 qubits, heart measured MPS 73.6 ->
# 277.6 ms/circuit from n_tr=40 to n_tr=160, and statevector 71.8 -> 69.9 over the same
# step: ~4x cheaper on the statevector at 160 rows. 14 and 15 qubits were never measured
# (no pilot dataset has that width), so the edge sits at 13, the widest point at which
# the statevector is measured to win; the true crossover at these row counts may lie
# above it.
#
# EMBEDDING_MIN_FEATURES is the other half of the third case: a dataset is embedded
# only when its width EXCEEDS this number, so 20 means widths 1-20 run unembedded and
# widths 21+ embed down to N_COMPONENTS.
# ---------------------------------------------------------------------------
STATEVECTOR_MAX_QUBITS = 13         # inclusive upper bound of band 1 (measured at pilot rows)
MPS_MAX_QUBITS = 20                 # inclusive upper bound of band 2
EMBEDDING_MIN_FEATURES = 20         # embed only when width > this
N_COMPONENTS = 8                    # embedded width, so band 3 lands back in band 1
# Where every layout's jobs read their embedded features (the config's embedding_cache).
# One directory for both layouts, so the combined and the split run of one dataset score
# their models on the same features. A split's file depends on its iteration number, not
# on --iter, so a run with more resamples reuses the files for the splits it shares.
EMBEDDING_CACHE_DIR = os.path.join(HERE, "embeddings")


def _load_cost_model():
    """The measured wall-clock model, imported lazily so the generator still runs bare.

    cost_model.py sits beside this file rather than inside the package: it is calibration
    data for this experiment, not library code, and it is only needed for --budget-hours.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "pilot_cost_model", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "cost_model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def backend_for(n_features, embed_above=EMBEDDING_MIN_FEATURES):
    """Return (backend, qubits_used, embeddings) for a dataset of this width.

    ``embed_above`` is the width above which a dataset is embedded to N_COMPONENTS. The
    default (20) keeps the MPS band for 14-20 features; manifest mode's --embed-above 13
    embeds every width the statevector cannot take, so no job needs MPS.
    """
    if n_features > embed_above:
        # --n-components can put the embedding itself past the statevector band (24);
        # it then runs on MPS like any other width there.
        bk = ("mps_simulator" if N_COMPONENTS > STATEVECTOR_MAX_QUBITS
              else "statevector_simulator")
        return bk, N_COMPONENTS, "['pca', 'umap']"
    if n_features > STATEVECTOR_MAX_QUBITS:
        return "mps_simulator", n_features, "['none']"
    return "statevector_simulator", n_features, "['none']"


# Entanglement values the tuner may choose, per backend. 'full' is excluded on MPS, and
# this is a feasibility constraint rather than a preference: MPS represents a state in a
# bond dimension that grows with entanglement, and 'full' puts q(q-1)/2 two-qubit gates
# in every rep instead of q-1. Measured per-circuit cost with 'full', same setup as the
# table above:
#
#     q    sv 'full'   mps 'full'    ratio
#    10      0.0155      0.1056       x6.8
#    13      0.0581      1.1556      x19.9
#    16      0.5980     44.5572      x74.5
#
# 44.6 s/circuit at 16 qubits is not a slow run, it is a dead job: labor (16 features,
# 57 rows) needs ~208k circuits for one qnn/vqc arm, so 'full' on MPS is ~2600 CPU-hours
# against a 24h wall, versus ~2.9 CPU-hours on 'linear'. The tuner samples this space
# freely, so leaving 'full' in it means any MPS-band trial can draw the value that kills
# the job. 'pairwise' measures identically to 'linear' on MPS at every width tested, so
# the MPS space keeps two of the three values and loses nothing in expressiveness.
ENTANGLEMENT_BY_BACKEND = {
    "statevector_simulator": "['linear', 'pairwise', 'full']",
    "mps_simulator": "['linear', 'pairwise']",
}


# ---------------------------------------------------------------------------
# The pilot set: 12 datasets.
#
# Picked to span the feature-cardinality range of the full corpus (4 -> 2000), to
# cover all four data sources rather than PMLB alone, to include two synthetic
# QUANTUM datasets, and to exercise all three backend bands (6 statevector,
# 2 MPS, 4 embedded). All are binary and free of missing values -- the load path in
# qprofiler does no imputation, so a dataset with NaNs cannot run as-is.
#
# Row counts were kept low on purpose: quantum cost is (circuits x per-circuit cost)
# and circuit count is linear or quadratic in ROWS, so rows dominate width.
# ---------------------------------------------------------------------------
DATASETS = [
    # (folder, csv, rows, features, why this one is here)
    ("pmlb_data", "analcatdata_lawsuit.csv", 264, 4,
     "narrowest case in the corpus; 4 qubits"),
    ("qdata/x_view", "eng_zz_n6_gq1_s0.csv", 300, 6,
     "QUANTUM dataset: engineered ZZ correlations, balanced 150/150"),
    ("pmlb_data", "appendicitis.csv", 106, 7,
     "small and narrow; cheapest full sweep in the pilot"),
    ("pmlb_data", "glass2.csv", 163, 9,
     "upper statevector band; 9 qubits"),
    ("qdata/x_view", "te_n10_s4_seed0_tau1.csv", 400, 10,
     "QUANTUM dataset: 10 qubits, statevector band, balanced 200/200"),
    ("libsvm_data", "heart.csv", 270, 13,
     "top of the statevector band; past the cache cliff, yet ~4x cheaper than MPS"),
    ("pmlb_data", "labor.csv", 57, 16,
     "deep MPS band at only 57 rows; the cheap MPS canary"),
    ("pmlb_data", "hepatitis.csv", 155, 19,
     "top of the MPS band; infeasible on a statevector, so this is the MPS test"),
    ("pmlb_data", "spect.csv", 267, 22,
     "just past the embedding threshold; 22 -> 8 components"),
    ("openMLCC18", "wdbc.csv", 569, 30,
     "widest openML case in the pilot; 30 -> 8 components"),
    ("libsvm_data", "sonar.csv", 208, 60,
     "60 -> 8 components, a 7.5x reduction"),
    ("libsvm_data", "colon_cancer.csv", 62, 2000,
     "extreme p >> n (2000 features, 62 rows); 2000 -> 8 components"),
]

CLASSICAL_MODELS = "['lr', 'svc', 'nb', 'dt', 'rf', 'xgb', 'catboost', 'mlp', 'tabpfn']"
QUANTUM_MODELS = "['qsvc', 'pqk', 'qnn', 'vqc', 'qpl']"
#: The quantum arms a manifest run gets when --models is not given. qnn was the weakest
#: and costliest arm on controlled run ctrl1, and its noisy validation scores pulled the
#: quantum side down (dropping it raised the quantum side on all 3 datasets); vqc shares
#: its cost. Both stay available: name them in --models (e.g. qsvc,pqk,qnn).
DEFAULT_QUANTUM_ARMS = ("qsvc", "pqk")
N_MODELS = 13   # 9 classical + 4 quantum; n_jobs is capped at this downstream anyway

TEMPLATE = r"""
## @@TITLE@@
## @@SHAPE@@
## @@WHY@@
## @@BANDNOTE@@
##
## Generated by generate_pilot_configs.py@@LAYOUTFLAG@@ -- regenerate rather than editing by hand.

# Name for this run. Used in output paths and in the hydra run directory below.
config_file_name: '@@NAME@@'

# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------
# Directory holding the CSVs. Must be absolute: hydra changes the working directory.
folder_path: '@@FOLDER@@'
# Which CSVs in folder_path to run. Names must include the .csv extension.
file_dataset: ['@@CSV@@']
# True if column 0 is a row-name/ID column to be used as the index and not a feature.
index_col: False

# ---------------------------------------------------------------------------
# Quantum execution backend
# ---------------------------------------------------------------------------
# Where the quantum circuits run. Options:
#   'statevector_simulator'  exact, noiseless, local. Reference Qiskit primitives.
#   'mps_simulator'          Aer matrix-product-state. Exact while entanglement is
#                            bounded; the affordable choice from ~10 qubits up.
#   'ibm_<name>'             real hardware, e.g. 'ibm_cleveland'; 'ibm_least' picks
#                            the least busy device. Needs qiskit_json_path below.
# This dataset uses @@QUBITS@@ qubits -> @@BACKEND_REASON@@
backend: '@@BACKEND@@'

# IBM Quantum credentials. Only read when backend starts with 'ibm'.
qiskit_json_path: '~/.qiskit/qiskit-ibm.json'
# TabPFN API token, as {"token": "..."}. Only read when 'tabpfn' is in classical_model.
tabpfn_json_path: '~/.config/qbiocode/tabpfn.json'

# Worker processes for the model loop. Capped at the number of models downstream, so
# @@NMODELS@@ is the useful maximum here. Do NOT use -1: each worker starts its own BLAS
# pool, and -1 workers x one pool each oversubscribes the host. Ask for the slots you
# were given and keep the per-process thread count at 1 (see @@SUBMIT@@).
n_jobs: @@NMODELS@@

# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
# Dimensionality reductions to run, each producing a separate set of results.
# Options: 'none', 'pca', 'umap', 'tsne', 'isomap', 'lle', 'mds', 'spectral',
#          'kernelpca', 'factor', 'nmf', 'quantum'. 'none' uses the raw features.
embeddings: @@EMBEDDINGS@@
# A dataset is embedded only when its feature count EXCEEDS this value; at or below it
# the embedding list collapses to a single unembedded pass. 20 = the MPS qubit ceiling.
embedding_min_features: @@MINFEAT@@
# Output width of every embedding. 8 keeps wide datasets inside the statevector band.
n_components: @@NCOMP@@
# Every embedding but 'none' is read from here, one file per (dataset, embedding, split),
# and none is computed in the job: seeded UMAP differs between CPU types, so jobs that
# embed for themselves score one arm's models on different features depending on the
# host they land on. @@SUBMIT@@ writes the files before it submits, with
#     python -m qbiocode.apps.qprofiler.embedding_cache <these configs>
# and a job whose files are missing or were written under other settings stops before
# fitting anything. null embeds in each job instead. A dataset that is not embedded
# reads nothing from here.
embedding_cache: @@EMBCACHE@@

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# The two lists are kept separate so the quantum/classical split is stated by the
# config rather than inferred from names. Internally they are concatenated into
# 'model'; do not also set 'model' here, it is derived.
# classical_model options: 'lr' 'svc' 'nb' 'dt' 'rf' 'xgb' 'catboost' 'mlp' 'tabpfn'
classical_model: @@CLASSICAL@@
# quantum_model options: 'qsvc' 'pqk' 'qnn' 'vqc' 'qpl'
#   qsvc  quantum-kernel SVC (sampler)      pqk  projected quantum kernel + classical SVC
#   qnn   EstimatorQNN classifier           vqc  variational classifier (sampler)
quantum_model: @@QUANTUM@@

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
# Averaging for f1 and precision/recall. Options:
#   'binary'   score the positive class only. Valid here: targets are ordinal-encoded
#              to {0, 1}, so the positive class is 1.
#   'weighted' per-class scores weighted by support (default here; robust to imbalance)
#   'macro'    unweighted mean over classes     'micro' pooled over all samples
#   None       return the per-class vector instead of a scalar
average: 'weighted'
# Multi-class strategy for roc_auc. Options: 'raise', 'ovr', 'ovo'.
# Inert in practice: qprofiler rejects any dataset with more than two classes, so this
# never fires. Left at 'raise' to keep it that way.
multi_class: 'raise'

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
seed: 42          # classical RNG: splits, model init, tuner sampling
q_seed: 42        # quantum RNG: qiskit algorithm_globals
shots: 1024       # measurement samples per circuit -- on the statevector backend TOO. Its
                  # sampler (qiskit StatevectorSampler, V2) has no analytic mode, so the
                  # sampler arms, qsvc's fidelity kernel and vqc's class probabilities,
                  # are 1024-shot estimates here exactly as on MPS. The estimator arms,
                  # qnn and pqk, are exact expectation values on the statevector.
resil_level: 1    # error mitigation level on IBM hardware (0-2). Ignored on simulators.

# ---------------------------------------------------------------------------
# Train/test protocol
# ---------------------------------------------------------------------------
# Test fraction. Two pressures point in opposite directions, so this is a compromise
# rather than an optimum, and the binding one differs by dataset.
#   DOWNWARD: the corrected resampled t-test has a variance floor 1.96*sqrt(r)*s with
#   r = test_size/(1-test_size). No value of `iter` crosses it. Holding that floor under
#   an epsilon of 0.05 requires test_size <= 0.2065 when the per-iteration scatter s is
#   0.05 -- and s is an assumption here, not a measurement; this pilot is what measures
#   it. The value 0.21 used earlier came from exactly this calculation rounded to two
#   decimals, but rounding UP crosses the line it was derived from: the floor at 0.21 is
#   0.0505, marginally above the epsilon it was chosen to respect.
#   UPWARD: balanced accuracy on a test set holding m minority rows can only move in
#   steps of 0.5/m. On the smallest datasets here -- labor (20 minority rows),
#   appendicitis (21), colon_cancer (22) -- that step is 0.100 to 0.125 for ANY
#   test_size <= 0.30. There epsilon = 0.05 sits below the metric's own resolution, and
#   no choice of test_size or iter fixes it; only more data would. Those datasets are
#   granularity-limited, and analyze_pilot.py flags them so their intervals are not read
#   as if they carried that precision.
# 0.20 satisfies the floor criterion (floor 0.0490 at s=0.05) and divides evenly.
test_size: @@TEST_SIZE@@
# Stratify the split. Options: ['y'] to preserve class balance, [] for none.
stratify: ['y']
# Feature scaling. Options: ['True'] or true (MinMaxScaler), 'StandardScaler',
# 'MinMaxScaler', 'None'/false. MinMaxScaler is what the quantum feature maps want:
# it bounds features, and every feature becomes a rotation angle.
scaling: ['True']
# Independent train/test resamples. Each gets a different split; results are reported
# per iteration so the resampled t-test has something to work with. Raising 5 -> 10
# narrows every per-dataset interval by ~28% for twice the compute. Most of that gain is
# NOT the 1/I term -- r already dominates it at this test_size -- but the t-quantile,
# which falls from 2.776 to 2.262 as df goes 4 -> 9. The pilot runs at 5 because its job
# is to surface plumbing failures; the full benchmark runs at 10.
iter: @@ITER@@
validation_split: 0.25   # held-out fraction inside the training set, for tuning
cross_validation: 5      # CV folds used by the classical tuner's objective

# ---------------------------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------------------------
# Master switch. When True, a model's results are labelled '<name>_opt' and REPLACE
# the untuned results -- so every arm in the comparison is tuned, not one of each.
grid_search: True
# Search strategy. Options: 'optuna' (sampled; honours n_trials) or 'grid'
# (exhaustive over the lists, ignores n_trials).
tuner: optuna
# Trials per classical model. Automatically reduced to the size of the search space
# when that space is finite, so a small block does not waste trials re-sampling.
n_trials: 50
# Tune the quantum models too. Without this the comparison is tuned-classical versus
# default-quantum, which is not a fair comparison.
tune_quantum: True
# Trials per quantum model. Together with freeze_quantum_params below, this is the
# dominant term in the wall clock -- see N_TRIALS_QUANTUM_DEFAULT in the generator.
n_trials_quantum: @@NTQ@@
# Tune once, on iteration 0, then reuse those parameters for the remaining iterations.
# This is what makes tuning the quantum arm affordable: cost per arm becomes
# n_trials_quantum + (iter - 1) fits instead of iter x n_trials_quantum.
# It is OPTIMISTIC for the quantum side, not a handicap: the resamples overlap (73-87% of
# a later iteration's test rows were iteration-0 training rows), while the classical arm
# re-tunes every iteration. A quantum win measured this way is not a lower bound; set
# False (or use disjoint folds) for confirmatory runs.
freeze_quantum_params: True
# Where the frozen parameters are cached. Per-config, so two configs cannot collide.
# The cache key includes the backend, so switching simulators re-tunes instead of
# silently reusing parameters chosen on a different one.
quantum_param_dir: '@@PARAMDIR@@'

# Where the fidelity Gram matrices are kept. QSVC hands its quantum kernel to libsvm as a
# callable, and sklearn does not retain what a callable returns -- so without this the most
# expensive object in the run (n_tr(n_tr-1)/2 + n_te*n_tr circuits, the arm that sets this
# job's wall clock) is built, used once and freed. Recording it adds no circuit; it only
# stops discarding what the fit already computed. Cost is one npz per arm, ~2.6 MB at the
# widest split here. Without it, kernel-target alignment, geometric separation against the
# classical kernel and the RKHS margin are unrecoverable at any price short of re-running.
# PQK writes here too, as proj_*.npz. Its kernel is cheap to recompute -- the head is an SVC
# over the cached .npy projections -- but recomputing it needs three things the cache does not
# hold: the labels in the row order of the projections (alignment is meaningless without
# them), X_train for the classical side of g(K_c || K_q), and the SVC's chosen kernel. That
# head searches kernel over ['linear','rbf','poly','sigmoid'], so it is NOT always RBF; a
# smoke run picked 'poly'. The projection cache is also keyed by a sha256 over the feature
# map AND dataset_fingerprint(X_train, X_test), so locating the right .npy after the fact
# requires already holding the exact split. The dump stores best_params alongside, so the
# kernel is rebuilt as fitted instead of assumed.
kernel_dump_dir: '@@KERNELDIR@@'

# ---------------------------------------------------------------------------
# Classical model defaults, used when grid_search is False
# ---------------------------------------------------------------------------
svc_args: { 'C': 0.01, 'gamma': 0.1, kernel: 'linear' }
dt_args: {'criterion': 'gini',
          'splitter': 'best',
          'max_depth': null,
          'min_samples_split': 2,
          'min_samples_leaf': 1
          }
nb_args: {'var_smoothing': 1.e-09}
lr_args: {'penalty': 'l2',
          'C': 1.0,
          'solver': 'liblinear',
          'max_iter': 10000
          }
rf_args: {'n_estimators': 100,
          'max_features': 'sqrt',
          'max_depth': null,
          'min_samples_split': 2,
          'min_samples_leaf': 1,
          'bootstrap': True
          }
mlp_args: {'hidden_layer_sizes': 100,
           'activation': 'relu',
           'max_iter': 10000,
           'solver': 'adam',
           'alpha': 0.0001,
           'learning_rate': 'constant',
           }
# nthread is XGBoost's own name for the cap the sklearn wrapper spells 'n_jobs'; both are
# accepted, and it is written this way here so it cannot be read as the top-level n_jobs
# above, which sizes the joblib fan-out instead. Unset, XGBoost takes omp_get_max_threads()
# -- so unlike CatBoost above, OMP_NUM_THREADS=1 from submit_pilot.sh does bound it. This
# pin is the inner belt: it makes the config correct on its own, for a qprofiler run
# launched by hand without that export. Measured on a 128-core node, one 42-row fit with no
# cap ran over 280 s and was killed; capped it took 0.06 s.
xgb_args: {'n_estimators': 200,
           'max_depth': 6,
           'learning_rate': 0.1,
           'subsample': 0.8,
           'colsample_bytree': 0.8,
           'min_child_weight': 1,
           'nthread': 1,
           }
# Parameters left out are left at CatBoost's own defaults, which it derives from the
# data and from each other -- naming one can change more than that one value.
# thread_count: 1 is not optional here. Unset, CatBoost takes every core, and it uses
# its own thread pool -- so OMP_NUM_THREADS does not bound it the way it bounds xgboost,
# torch and BLAS. With n_jobs workers each running one model, unset means n_jobs x ncores.
# 'verbose' is deliberately NOT set here. CatBoost's training chatter is already silenced
# by _QUIET inside compute_catboost, and model_run splats this block into the same kwarg
# namespace as its own 'verbose' argument (which selects the result summary) -- so naming
# it raised TypeError while the delayed() list was built, killing all 13 models before any
# of them fit. model_run now drops it with a warning; leaving it out keeps the log clean.
catboost_args: {'iterations': 200,
                'depth': 6,
                'learning_rate': 0.1,
                'l2_leaf_reg': 3.0,
                'thread_count': 1,
                }
tabpfn_args: {'model_version': 'v2',
              'n_estimators': 4,
              'softmax_temperature': 0.9,
              'balance_probabilities': False,
              'average_before_softmax': False,
              }

# ---------------------------------------------------------------------------
# Classical search spaces, used when grid_search is True
# ---------------------------------------------------------------------------
# A list is a choice; a {low, high} mapping is a range ('log: true' samples it
# logarithmically). A block of pure lists has a finite size, and n_trials is reduced
# to it; one range makes the space infinite and all n_trials are used.
gridsearch_svc_args: {'C': {low: 1.0e-3, high: 1.0e+2, log: true},
                      'gamma': {low: 1.0e-4, high: 1.0e+1, log: true},
                      'kernel': ['linear', 'rbf', 'poly', 'sigmoid']
                      }
gridsearch_dt_args: {'criterion': ['gini', 'entropy', 'log_loss'],
                     'splitter': ['best', 'random'],
                     'max_depth': [3, 5, 10, 20, null],
                     'min_samples_split': [2, 5, 10],
                     'min_samples_leaf': [1, 2, 4]
                     }
gridsearch_nb_args: {'var_smoothing': [1.e-09, 1.e-08, 1.e-07, 1.e-06, 1.e-05, 1.e-04, 1.e-03, 1.e-02]}
gridsearch_lr_args: {'penalty': ['l1', 'l2'],
                     'C': [1.e-03, 1.e-02, 1.e-01, 1.e+00, 1.e+01, 1.e+02, 1.e+03],
                     'solver': ['liblinear', 'saga'],
                     'max_iter': [5000, 10000]
                     }
gridsearch_rf_args: {'n_estimators': [10, 50, 100, 200],
                     'max_features': ['sqrt', 'log2'],
                     'max_depth': [10, 20, 30, null],
                     'min_samples_split': [2, 5, 10],
                     'min_samples_leaf': [1, 2, 4],
                     'bootstrap': [True, False]
                     }
gridsearch_mlp_args: {'hidden_layer_sizes': [[20,],[50,],[100,]],
                      'activation': ['tanh', 'relu'],
                      'max_iter': [5000, 10000],
                      'solver': ['sgd', 'adam'],
                      'alpha': [0.0001, 0.05],
                      'learning_rate': ['constant','adaptive'],
                      }
# nthread is pinned for every trial, for the reason given on xgb_args. It has to be
# repeated here: grid_search: True replaces the untuned path rather than adding to it, so
# with tuning on this block is the only one model_run reads for xgb.
gridsearch_xgb_args: {'n_estimators': [100, 200, 400],
                      'max_depth': [3, 6, 9],
                      'learning_rate': {low: 1.0e-2, high: 3.0e-1, log: true},
                      'subsample': {low: 0.6, high: 1.0},
                      'colsample_bytree': {low: 0.6, high: 1.0},
                      'min_child_weight': [1, 3, 5],
                      'nthread': [1],
                      }
# thread_count is pinned for every trial, for the reason given on catboost_args.
gridsearch_catboost_args: {'iterations': [100, 200, 400],
                           'depth': [4, 6, 8],
                           'learning_rate': {low: 1.0e-2, high: 3.0e-1, log: true},
                           'l2_leaf_reg': {low: 1.0, high: 1.0e+1, log: true},
                           'thread_count': [1],
                           }
gridsearch_tabpfn_args: {'model_version': 'v2',
                         'n_estimators': [1, 2, 4, 8],
                         'softmax_temperature': [0.75, 0.9, 1.0],
                         'balance_probabilities': [True, False],
                         'average_before_softmax': [True, False],
                         }

# ---------------------------------------------------------------------------
# Quantum model defaults, used when tune_quantum is False
# ---------------------------------------------------------------------------
# Shared keys and their options:
#   encoding      'Z'  ZFeatureMap, product state, no entangling gates
#                 'ZZ' ZZFeatureMap, pairwise entangling phases
#                 'P'  PauliFeatureMap, arbitrary Pauli strings
#   entanglement  'linear' 'full' 'reverse_linear' 'pairwise' 'circular' 'sca'
#                 Two-qubit gate count per rep: linear/pairwise ~q, full ~q(q-1)/2.
#                 On mps_simulator this is the knob that decides cost: 'full' grows the
#                 bond dimension, measured at 44.6 s/circuit at 16 qubits against 0.049
#                 for linear (x910) and 0.60 for the same circuit on a statevector.
#                 That is why the tuning space below omits 'full' on mps_simulator; do
#                 not add it back for an MPS-band dataset.
#   reps          feature-map repetitions. Depth and expressivity scale with it; so
#                 does runtime, linearly.
#   primitive     'sampler' (measurement probabilities) or 'estimator' (expectations)
#   ansatz_type   'amp' RealAmplitudes, 'esu2' EfficientSU2, 'twolocal' TwoLocal
#   local_optimizer  'COBYLA' 'L_BFGS_B' 'SPSA' 'GradientDescent'
#   maxiter       optimizer iterations. For qnn/vqc the circuit count is
#                 maxiter x n_train, which makes these the most expensive arms.
qnn_args: {'primitive': 'estimator',
           'local_optimizer': 'COBYLA',
           'encoding': ZZ,
           'entanglement': 'linear',
           'reps': 2,
           'maxiter': 100,
           'ansatz_type': 'amp'
           }
qsvc_args: {'C': 0.01,
            'pegasos': False,
            'encoding': ZZ,
            'entanglement': 'linear',
            'reps': 2,
            'primitive': 'sampler',
            }
vqc_args: {'primitive': 'sampler',
           'local_optimizer': 'COBYLA',
           'maxiter': 100,
           'encoding': ZZ,
           'entanglement': 'linear',
           'reps': 2,
           'ansatz_type': 'amp'
           }
pqk_args: {'encoding': ZZ,
           'entanglement': 'pairwise',
           'primitive': 'estimator',
           'reps': 4
           }

# ---------------------------------------------------------------------------
# Quantum search spaces, used when grid_search AND tune_quantum are both True
# ---------------------------------------------------------------------------
# Same syntax as the classical blocks. Every trial is a full quantum fit, so the
# per-model trial budget is spent where it buys the most:
#   reps is tuned over a real range here, not just [1, 2] -- circuit depth is as
#   influential as the encoding, and for pqk it is close to free (its circuit count is
#   linear in rows and its projections are cached), so pqk explores reps furthest.
#   qnn/vqc stop at 3: their circuit count is maxiter x n_train x depth.
#   bandwidth scales the [0, 1] features before the feature map -- the quantum arms'
#   gamma. Without it every quantum kernel ran at one angle range; in kernel_exps the
#   optimum was ~pi for Z and ~pi/32 for ZZ. The range is pi/32 .. 2*pi, log scale.
gridsearch_qsvc_args: {'encoding': ['Z', 'ZZ', 'P'],
                       'reps': [1, 2, 3, 4],
                       'entanglement': @@ENTSPACE@@,
                       'C': {low: 1.0e-2, high: 1.0e+2, log: true},
                       'bandwidth': {low: 0.0982, high: 6.2832, log: true}
                      }
gridsearch_pqk_args: {'encoding': ['Z', 'ZZ', 'P'],
                      'reps': [1, 2, 3, 4, 6],
                      'entanglement': @@ENTSPACE@@,
                      'bandwidth': {low: 0.0982, high: 6.2832, log: true}
                      }
#   qnn pins 'primitive' as a one-element list on purpose: the tuned path builds its
#   kwargs from gridsearch_<model>_args only and never reads qnn_args, and qnn is the one
#   arm whose qnn_args value ('estimator') differs from its function default ('sampler').
#   local_optimizer is pinned to COBYLA the same way. L_BFGS_B is gradient-based, and with
#   no gradient supplied qiskit builds a parameter-shift one: 2 x n_params circuits per row
#   per step instead of 1. Measured on this path at 8 qubits, 40 rows, amp reps=2
#   (2026-09-28): vqc 16.8 s/iteration against 0.029 for COBYLA (x580), qnn 8.3 against
#   0.043 (x190). One L_BFGS_B trial on wdbc is then hours, and the first pilot spent its
#   whole first hour inside single trials, so do not add it back without pricing it.
gridsearch_qnn_args: {'encoding': ['Z', 'ZZ'],
                      'reps': [1, 2, 3],
                      'ansatz_type': ['amp', 'esu2'],
                      'local_optimizer': ['COBYLA'],
                      'primitive': ['estimator'],
                      'maxiter': {low: 50, high: 200}
                      }
gridsearch_vqc_args: {'encoding': ['Z', 'ZZ'],
                      'reps': [1, 2, 3],
                      'ansatz_type': ['amp', 'esu2'],
                      'local_optimizer': ['COBYLA'],
                      'maxiter': {low: 50, high: 200}
                      }

# ---------------------------------------------------------------------------
# Output location. Absolute, because hydra changes the working directory.
# ---------------------------------------------------------------------------
hydra:
  run:
    dir: @@RUNDIR@@/results/${config_file_name}/${backend}_${now:%Y-%m-%d_%H-%M-%S}
""".lstrip("\n")

BAND_NOTE = {
    "statevector_simulator": (
        "{q} qubits, under the {lim}-qubit statevector limit -> exact statevector."
    ),
    "mps_simulator": (
        "{q} qubits, inside the 10-{mps} band -> Aer MPS "
        "(a dense statevector of 2**{q} amplitudes is the thing being avoided)."
    ),
}
EMBED_NOTE = (
    "{w} features > {minf}, so PCA and UMAP reduce to {nc} components "
    "-> {nc} qubits -> exact statevector."
)


def split_jobs(feats):
    """The (embedding, model) pairs of one dataset under --layout split, heaviest first.

    Every model on every embedding the combined config would run -- no more, no fewer.
    """
    _, _, embeddings = backend_for(feats)
    models = ast.literal_eval(QUANTUM_MODELS) + ast.literal_eval(CLASSICAL_MODELS)
    return [(emb, m) for emb in ast.literal_eval(embeddings) for m in models]


#: The composed split layout's shared config, one per dataset directory. Hydra finds it
#: through each job file's defaults list; status.py and collate_results.py skip every
#: _-prefixed YAML as not a job, and submit_runs.sh submits only what MANIFEST.tsv lists.
PROTOCOL = "_protocol"
#: What the protocol holds where a job file must set the value: OmegaConf's MISSING, so a
#: job file that forgets a key -- or the protocol run by itself -- stops at it.
UNSET = "???"
#: The template tokens that say which job a split config is, and where it writes.
JOB_TOKENS = ("@@NAME@@", "@@EMBEDDINGS@@", "@@CLASSICAL@@", "@@QUANTUM@@",
              "@@PARAMDIR@@", "@@KERNELDIR@@")

JOB_TEMPLATE = r"""
## @@TITLE@@
## Only which job this is and where it writes. Everything else -- data, split, seeds,
## trial budgets, search spaces, output directory -- is this dataset's shared protocol,
## @@PROTOCOL@@.yaml beside this file; the keys below fill in the ones it leaves @@UNSET@@.
## Generated by generate_pilot_configs.py --layout split -- regenerate rather than editing by hand.
defaults:
  - @@PROTOCOL@@
  - _self_          # this file last, so its keys override the protocol's

config_file_name: '@@NAME@@'
embeddings: @@EMBEDDINGS@@
classical_model: @@CLASSICAL@@
quantum_model: @@QUANTUM@@
quantum_param_dir: '@@PARAMDIR@@'
kernel_dump_dir: '@@KERNELDIR@@'
""".lstrip("\n")


def _job_title(idx, folder, csv, emb, model):
    return (f"PILOT {idx:02d} of {len(DATASETS)} -- {folder}/{csv} -- ONE JOB: "
            f"{model} on embedding '{emb}'")


def _job_values(dataset, feats, emb, model, runs_dir):
    """{token: text} for the JOB_TOKENS of the split-layout job (emb, model)."""
    _, _, embeddings = backend_for(feats)
    if emb not in ast.literal_eval(embeddings):
        raise ValueError(f"{dataset} does not run embedding {emb!r}; it runs {embeddings}")
    classical, quantum = ast.literal_eval(CLASSICAL_MODELS), ast.literal_eval(QUANTUM_MODELS)
    if model not in classical + quantum:
        raise ValueError(f"unknown model {model!r}")
    name = f"{dataset}_{emb}_{model}"
    # Everything this job writes lives under its dataset's directory, and the two caches
    # are per CONFIG, not per dataset: the tuner's trials dump with an empty data_key
    # (proj_pqk_.npz), so the pca and umap pqk jobs of one dataset would otherwise write
    # the same file concurrently. No two jobs share a writable path.
    rundir = os.path.join(runs_dir, dataset)
    return dict(zip(JOB_TOKENS, (
        name,
        f"['{emb}']",
        f"['{model}']" if model in classical else "[]",
        f"['{model}']" if model in quantum else "[]",
        os.path.join(rundir, "quantum_tuned_params", name),
        os.path.join(rundir, "kernels", name),
    )))


def build_job(idx, folder, csv, feats, emb, model, runs_dir=RUNS_DIR):
    """The composed split layout's job file for (emb, model): the job keys, over PROTOCOL."""
    body = JOB_TEMPLATE
    for token, value in [("@@TITLE@@", _job_title(idx, folder, csv, emb, model)),
                         ("@@PROTOCOL@@", PROTOCOL), ("@@UNSET@@", UNSET),
                         *_job_values(csv[:-4], feats, emb, model, runs_dir).items()]:
        body = body.replace(token, value)
    assert "@@" not in body, f"unsubstituted token in {csv[:-4]}_{emb}_{model}"
    return f"{csv[:-4]}_{emb}_{model}", body


def load_config(path):
    """A config as hydra composes it, its own ``hydra`` node included and nothing resolved.

    A composed job file's defaults list is merged in order, _self_ where it is listed (last
    when it is not, hydra 1.1's rule). Only what this generator writes is understood --
    names of configs in the same directory, and _self_ -- and anything else is refused
    rather than guessed at. A config without a defaults list comes back as it is.
    """
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(path)
    defaults = cfg.pop("defaults", None)
    if defaults is None:
        return cfg
    layers = []
    for entry in defaults:
        if entry == "_self_":
            layers.append(cfg)
        elif isinstance(entry, str) and entry and not set(entry) & set("/@:= "):
            layers.append(load_config(os.path.join(os.path.dirname(path), f"{entry}.yaml")))
        else:
            raise ValueError(f"{path}: defaults entry {entry!r} is not a same-directory "
                             f"config name, which is all load_config understands")
    if "_self_" not in defaults:
        layers.append(cfg)
    return OmegaConf.merge(*layers)


def feature_selection_block(n_features):
    """The ``feature_selection`` YAML a job carries, or "" when none is configured.

    Empty rather than ``method: none`` on purpose: a config with no block produces the
    embedding-cache spec it produced before the stage existed, so a cache computed by an
    earlier sweep still serves it (qprofiler._spec_settings omits the key for the same
    reason). Writing the block out always would invalidate every cached file for a
    setting that did not touch the data.
    """
    if not n_features:
        return ""
    return (
        "# Keep the top-N columns by variance, chosen on each training fold and applied\n"
        "# to its held-out side -- before scaling, because MinMaxScaler divides every\n"
        "# column by its own range and so destroys the variance ranking this reads.\n"
        "# The kept columns differ per split and per stage; they are recorded in the\n"
        "# selected_features/ sidecar, which is the only place they can be read back.\n"
        "feature_selection:\n"
        "  method: variance\n"
        f"  n_features: {int(n_features)}\n"
        "  fit_scope: train_fold\n"
    )


def build(idx, folder, csv, rows, feats, why, n_iter=ITER_DEFAULT,
          test_size=TEST_SIZE_DEFAULT, n_trials_quantum=N_TRIALS_QUANTUM_DEFAULT,
          emb=None, model=None, runs_dir=RUNS_DIR, protocol=False,
          embedding_cache=EMBEDDING_CACHE_DIR, job=None, title=None,
          embed_above=EMBEDDING_MIN_FEATURES):
    """One config. With ``model`` (and ``emb``) set, the self-contained split-layout job for
    that pair. With ``protocol``, the dataset's PROTOCOL for build_job's files: the same
    text as any of its jobs, with the job keys left UNSET. ``embedding_cache`` is the
    directory the jobs read their embedded features from, or None to embed in each job.

    ``job`` ({JOB_TOKENS token: text}) and ``title`` replace the job keys and the title of a
    split-layout job outright; build_manifest_job uses them for its model groups, which
    _job_values cannot express. An absolute ``folder`` is used as it is, a relative one is
    read under DATA_ROOT."""
    if embedding_cache and not os.path.isabs(embedding_cache):
        # qprofiler refuses a relative one: every job runs from its own output directory.
        raise ValueError(f"embedding_cache must be an absolute path, got {embedding_cache!r}")
    split = model is not None or protocol or job is not None
    dataset = csv[:-4]
    backend, qubits, embeddings = backend_for(feats, embed_above)
    if split:
        if protocol:
            job = dict.fromkeys(JOB_TOKENS, UNSET)
            name = PROTOCOL
            title = (f"PILOT {idx:02d} of {len(DATASETS)} -- {folder}/{csv} -- SHARED PROTOCOL "
                     f"of the {len(split_jobs(feats))} jobs in this directory.\n"
                     f"## Each job file here pulls this in (defaults: [{PROTOCOL}, _self_]) and "
                     f"sets the keys\n## left {UNSET} below: which job it is and where it "
                     f"writes. Run a job file, never this one.")
        elif job is not None:
            if title is None:
                raise ValueError("a job given as token values needs its title too")
            name = job["@@NAME@@"]
        else:
            job = _job_values(dataset, feats, emb, model, runs_dir)
            name = job["@@NAME@@"]
            title = _job_title(idx, folder, csv, emb, model)
        n_models = 1
        rundir = os.path.join(runs_dir, dataset)
        layout_flag, submit = " --layout split", "submit_runs.sh"
    else:
        name = f"pilot{idx:02d}_{dataset}"
        job = dict(zip(JOB_TOKENS, (name, embeddings, CLASSICAL_MODELS, QUANTUM_MODELS,
                                    f"{HERE}/quantum_tuned_params/{name}",
                                    f"{HERE}/kernels/{name}")))
        n_models = N_MODELS
        rundir = HERE
        title = f"PILOT {idx:02d} of {len(DATASETS)} -- {folder}/{csv}"
        layout_flag, submit = "", "submit_pilot.sh"
    embedded = feats > embed_above
    if embedded:
        bandnote = EMBED_NOTE.format(w=feats, minf=embed_above, nc=N_COMPONENTS)
        reason = (
            f"embedded from {feats} features to {N_COMPONENTS} components, "
            f"so the circuits are {N_COMPONENTS}-qubit"
            + (" and exact." if N_COMPONENTS <= STATEVECTOR_MAX_QUBITS
               else ", on MPS.")
        )
    else:
        bandnote = BAND_NOTE[backend].format(
            q=qubits, lim=STATEVECTOR_MAX_QUBITS, mps=MPS_MAX_QUBITS
        )
        reason = (
            "an exact statevector is still cheap at this width."
            if backend == "statevector_simulator"
            else "a dense statevector is no longer affordable at this width."
        )
    body = TEMPLATE
    for token, value in [
        ("@@TITLE@@", title),
        ("@@LAYOUTFLAG@@", layout_flag),
        ("@@SUBMIT@@", submit),
        ("@@SHAPE@@", f"{rows} rows x {feats} features, binary target, no missing values."),
        ("@@WHY@@", f"In the pilot because: {why}."),
        ("@@BANDNOTE@@", bandnote),
        ("@@FOLDER@@", folder if os.path.isabs(folder) else f"{DATA_ROOT}/{folder}"),
        ("@@CSV@@", csv),
        ("@@BACKEND@@", backend),
        ("@@BACKEND_REASON@@", reason),
        ("@@QUBITS@@", str(qubits)),
        # Backend-dependent, for the feasibility reason recorded at
        # ENTANGLEMENT_BY_BACKEND: an MPS-band dataset must not be able to draw
        # 'full'. Keyed on the resolved backend, so a dataset that moves band
        # because its width changed cannot keep the wrong space.
        ("@@ENTSPACE@@", ENTANGLEMENT_BY_BACKEND[backend]),
        ("@@MINFEAT@@", str(embed_above)),
        ("@@NCOMP@@", str(N_COMPONENTS)),
        ("@@EMBCACHE@@", f"'{embedding_cache}'" if embedding_cache else "null"),
        ("@@NMODELS@@", str(n_models)),
        ("@@RUNDIR@@", rundir),
        ("@@ITER@@", str(n_iter)),
        ("@@TEST_SIZE@@", f"{test_size:g}"),
        ("@@NTQ@@", str(n_trials_quantum)),
        *job.items(),
    ]:
        body = body.replace(token, value)
    assert "@@" not in body, f"unsubstituted token in {name}: {body[body.index('@@'):][:40]}"
    return name, body


# ---------------------------------------------------------------------------
# --split-mode manifest: the fold protocol (tests/test_pilot_split_contract.py,
# TestTheManifestModeGenerator).
#
# The outer splits are no longer drawn by qprofiler: each curated dataset
# <datasets-root>/<id>/<id>.csv has a frozen manifest <split-dir>/<id>.json
# (benchmark/make_splits.py) pinning a repeated stratified K-fold, and a job runs ONE of its
# splits, by global iteration = repeat * k + fold + 1. A job is one (dataset, iteration,
# embedding, group): the nine classical arms share one job (minutes each, run one after
# another), and every quantum arm is a group of its own (hours). Every arm tunes afresh in
# every split with the same trial budget, so freeze_quantum_params is off and
# n_trials_quantum equals n_trials. A manifest-mode run lives in its own tree,
# <runs-dir>/<run-id>/, with its own embedding cache, and its LSF jobs are named
# p10_<run-id>_<config>, so neither can collide with another run's.
# ---------------------------------------------------------------------------
SPLIT_MODES = ("internal", "manifest")
RUNS_CV_DIR = os.path.join(HERE, "runs_cv")
#: Trials per arm in manifest mode, trial 0 being the configured defaults.
N_TRIALS_DEFAULT = 30
#: LSF wall per job in manifest mode, when --wall does not say otherwise.
WALL_DEFAULT = "72:00"
#: The group that holds every classical arm of a job.
CLASSICAL_GROUP = "classical"
#: --models token for "no classical job": see model_groups.
NO_CLASSICAL = "noclassical"
#: qnn's observable: Z on every qubit ('global', compute_qnn's default) or on qubit 0 only
#: ('local', VQC's model). 'tune' puts both in qnn's search space.
QNN_READOUTS = ("tune", "global", "local")
#: A job name is JOB_NAME_PREFIX + run id + '_' + config; submit_runs.sh and status.py
#: build it the same way, from MANIFEST.tsv's run_id column.
JOB_NAME_PREFIX = "p10_"
#: The MANIFEST.tsv columns of both modes, in order. Consumers read the first thirteen
#: by position (submit_runs.sh), so manifest mode only appends.
MANIFEST_COLUMNS = ("config", "dataset", "embedding", "model", "arm", "backend", "qubits",
                    "rows", "n_trials_quantum", "iter", "exp_h", "bound_h", "yaml")
MANIFEST_MODE_COLUMNS = ("split_mode", "iteration", "repeat", "fold", "group", "run_id",
                         "wall", "models", "n_trials", "qnn_readout", "sel_datasets",
                         "sel_models", "sel_splits", "split_dir", "datasets_root",
                         "manifest_sha256", "n_splits", "cost_extrapolated", "embed_above")

_WALL_RE = r"\d+:[0-5]\d"


def parse_splits(text):
    """``--splits``: 'all', or global iterations as '1-5', '1,6,11' or a mix ('1-3,7').

    Returns 'all' or a sorted list of distinct positive ints.
    """
    import re

    text = str(text).strip()
    if text == "all":
        return "all"
    out = set()
    for part in text.split(","):
        part = part.strip()
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise ValueError(f"--splits: {part!r} is not an iteration or a range a-b")
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        if lo < 1 or hi < lo:
            raise ValueError(f"--splits: {part!r} is not a range of iterations >= 1")
        out.update(range(lo, hi + 1))
    return sorted(out)


def parse_wall(text, groups):
    """``--wall``: one LSF wall for every job ('4:00'), or one per group
    ('classical=0:45,qsvc=2:00,pqk=2:00,qnn=4:00', with an optional '*=H:MM' for the groups
    not named). Any value may be 'auto': that job's wall is computed from the cost model
    (cost_model.manifest_job_hours, then auto_wall). Returns {group: 'H:MM' or 'auto'} over
    ``groups``; a group left without a wall, a name that is not one of ``groups`` or a
    value that is neither H:MM nor auto is an error.
    """
    import re

    def ok(val):
        return val == "auto" or re.fullmatch(_WALL_RE, val)

    text = str(text).strip()
    if "=" not in text:
        if not ok(text):
            raise ValueError(f"--wall: {text!r} is neither H:MM nor auto")
        return {g: text for g in groups}
    given = {}
    for part in text.split(","):
        key, sep, val = (s.strip() for s in part.partition("="))
        if not sep or not ok(val):
            raise ValueError(f"--wall: {part!r} is not group=H:MM or group=auto")
        if key != "*" and key not in groups:
            raise ValueError(f"--wall names group {key!r}, which this run does not have "
                             f"(its groups: {', '.join(groups)})")
        given[key] = val
    missing = [g for g in groups if g not in given and "*" not in given]
    if missing:
        raise ValueError(f"--wall gives no wall for {', '.join(missing)}; name them or add "
                         f"'*=H:MM'")
    return {g: given.get(g, given.get("*")) for g in groups}


def parse_splits_per_job(text, groups):
    """``--splits-per-job``: how many outer splits one job runs, per group.

    One value for every group ('1', '15', 'all') or per group ('classical=all,*=1').
    'all' puts every selected split of a (dataset, embedding) in one job. A classical job
    takes minutes per split, so batching its splits removes most of the per-job LSF and
    startup overhead; a quantum job is long enough on its own. Returns {group: int or None},
    None meaning all.
    """
    def val(v, where):
        if v == "all":
            return None
        if not v.isdigit() or int(v) < 1:
            raise ValueError(f"--splits-per-job: {where!r} is not a positive count or 'all'")
        return int(v)

    text = str(text).strip()
    if "=" not in text:
        return {g: val(text, text) for g in groups}
    given = {}
    for part in text.split(","):
        key, sep, v = (x.strip() for x in part.partition("="))
        if not sep:
            raise ValueError(f"--splits-per-job: {part!r} is not group=N")
        if key != "*" and key not in groups:
            raise ValueError(f"--splits-per-job names group {key!r}, which this run does not "
                             f"have (its groups: {', '.join(groups)})")
        given[key] = val(v, part)
    return {g: given.get(g, given.get("*", 1)) for g in groups}


def chunk_splits(iterations, size):
    """Consecutive chunks of ``iterations`` (in order), ``size`` each (None: one chunk)."""
    its = list(iterations)
    size = len(its) if size is None else size
    return [its[i:i + size] for i in range(0, len(its), size)]


def model_groups(models=None):
    """[(group, classical arms, quantum arms)] of one (dataset, iteration, embedding),
    heaviest first: each quantum arm alone, then the classical group.

    ``models`` is the --models subset (None: DEFAULT_QUANTUM_ARMS and the classical group;
    qnn and vqc only when named). Naming no classical arm keeps the
    classical group whole; naming some (or 'classical') keeps those (or all nine).
    """
    classical, quantum = ast.literal_eval(CLASSICAL_MODELS), ast.literal_eval(QUANTUM_MODELS)
    if models is None:
        return [(q, [], [q]) for q in DEFAULT_QUANTUM_ARMS] + [(CLASSICAL_GROUP, classical, [])]
    unknown = [m for m in models
               if m not in classical + quantum + [CLASSICAL_GROUP, NO_CLASSICAL]]
    if unknown:
        raise ValueError(f"--models: unknown arm(s) {', '.join(unknown)}; the arms are "
                         f"{', '.join(quantum + classical)} (or '{CLASSICAL_GROUP}')")
    named = [c for c in classical if c in models]
    groups = [(q, [], [q]) for q in quantum if q in models]
    # A list naming only quantum arms, and saying so with 'noclassical', runs no
    # classical job. Without the flag the classical group is kept whole, as it always
    # was, because a run with no classical comparison is usually a mistake -- but a
    # follow-up campaign whose comparison is an EARLIER run on identical splits is the
    # case where repeating nine classical arms buys nothing.
    if NO_CLASSICAL in models:
        if named or CLASSICAL_GROUP in models:
            raise ValueError(f"--models: '{NO_CLASSICAL}' contradicts the classical "
                             f"arm(s) named alongside it")
        if not groups:
            raise ValueError(f"--models: '{NO_CLASSICAL}' leaves no arm at all")
        return groups
    keep = classical if CLASSICAL_GROUP in models or not named else named
    return groups + [(CLASSICAL_GROUP, keep, [])]


def resolve_dataset(name, datasets_root):
    """The curated id of ``name`` under ``datasets_root``: ``name`` itself when
    <root>/<name>/<name>.csv exists, else the one id ending in '__<name>' (a pilot name such
    as 'spect' -> 'pmlb__spect'). Returns None when nothing matches; several matches are
    an error, never a guess.
    """
    if os.path.isfile(os.path.join(datasets_root, name, f"{name}.csv")):
        return name
    hits = sorted(d for d in os.listdir(datasets_root)
                  if d.endswith(f"__{name}")
                  and os.path.isfile(os.path.join(datasets_root, d, f"{d}.csv")))
    if len(hits) > 1:
        raise ValueError(f"dataset {name!r} is ambiguous under {datasets_root}: "
                         f"{', '.join(hits)}; name the curated id")
    return hits[0] if hits else None


def curated_dataset(dataset_id, datasets_root):
    """{id, folder, csv, rows, feats, sha256} of a curated dataset, from its meta.yaml."""
    from omegaconf import OmegaConf

    folder = os.path.abspath(os.path.join(datasets_root, dataset_id))
    meta_path = os.path.join(folder, "meta.yaml")
    if not os.path.isfile(meta_path):
        raise ValueError(f"{dataset_id}: no meta.yaml in {folder} (curate.py writes it)")
    meta = OmegaConf.to_container(OmegaConf.load(meta_path))
    return {"id": dataset_id, "folder": folder, "csv": f"{dataset_id}.csv",
            "rows": int(meta["n"]), "feats": int(meta["p"]), "sha256": meta.get("sha256")}


def read_split_manifest(split_dir, dataset_id):
    """{sha256, k, splits: {iteration: (repeat, fold)}} of <split_dir>/<id>.json, or None.

    Read as plain JSON rather than through qprofiler's split_manifest reader, which only
    takes schema 2: the generator needs the iterations, and a record without 'repeat' is
    repeat 0 (a single-repeat manifest). qprofiler checks the rest when the job runs.
    """
    import json

    path = os.path.join(split_dir, f"{dataset_id}.json")
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        doc = json.load(fh)
    k = int(doc["k"])
    splits = {}
    for rec in doc["folds"]:
        repeat, fold = int(rec.get("repeat", 0)), int(rec["fold"])
        splits[repeat * k + fold + 1] = (repeat, fold)
    return {"sha256": doc.get("sha256"), "k": k, "splits": dict(sorted(splits.items()))}


def manifest_job_name(dataset_id, emb, iteration, group):
    """A manifest-mode config name: ``<id>_<embedding>_i<iteration>_<group>``.

    ``iteration`` is one split or a list of them; a job of several splits is named by its
    first and last (``i01-15``), which is unique because a job's splits are a consecutive
    chunk of the selected ones.
    """
    its = [iteration] if isinstance(iteration, int) else list(iteration)
    tag = f"i{its[0]:02d}" if len(its) == 1 else f"i{its[0]:02d}-{its[-1]:02d}"
    return f"{dataset_id}_{emb}_{tag}_{group}"


def _swap(body, old, new):
    """``body`` with the one occurrence of ``old`` replaced; anything else is a bug here."""
    n = body.count(old)
    if n != 1:
        raise AssertionError(f"expected one {old[:60]!r} in the template, found {n}")
    return body.replace(old, new)


def _splits_phrase(iteration, repeat, fold):
    """'split 3 (repeat 0, fold 2)', or for a batch 'splits 1-15 (repeats 0-2)'."""
    if isinstance(iteration, int):
        return f"split {iteration} (repeat {repeat}, fold {fold})"
    its, reps = list(iteration), sorted(set(repeat))
    if len(its) == 1:
        return f"split {its[0]} (repeat {repeat[0]}, fold {fold[0]})"
    rtxt = f"repeat {reps[0]}" if len(reps) == 1 else f"repeats {reps[0]}-{reps[-1]}"
    return f"splits {its[0]}-{its[-1]} ({len(its)} splits, {rtxt})"


#: The --quantum-space wide search, for pqk and qpl. Discrete throughout, for the reason
#: the shipped config gives for bandwidth: a selected value that is one of a few known
#: constants is what makes the selected_<name> columns comparable across splits and
#: datasets, and lets the tuner cap n_trials at the space size.
#:
#: bandwidth stops at pi. Features reach the map in [0, 1] and the map applies P(2x), so
#: pi is one full rotation; past it two different feature values land on one rotation,
#: and a wider range only adds configurations that collide with ones already in it.
#: The eight values are log-spaced from pi/64, and keep 1.0 -- the value every earlier
#: run used -- so each search includes the configuration those results came from.
WIDE_QUANTUM_SPACE = {
    "encoding": ["Z", "ZZ", "P"],
    "reps": [1, 2, 3, 4, 6],
    "entanglement": ["linear", "full", "pairwise", "circular"],
    "bandwidth": [0.0491, 0.0982, 0.1963, 0.3927, 0.7854, 1.0, 1.5708, 3.1416],
}

#: The template's pqk search space, for a qpl job on --quantum-space default: qpl searches
#: the same projection pqk does, so the two arms differ only in their downstream model.
DEFAULT_PROJECTION_SPACE = {
    "encoding": ["Z", "ZZ", "P"],
    "reps": [1, 2, 3, 4, 6],
    "entanglement": ["linear", "pairwise", "full"],
    "bandwidth": [0.0982, 0.3927, 1.0, 1.5708, 2.3562, 3.1416],
}

#: The --quantum-space heisenberg search: the Hamiltonian-evolution embedding of Huang et
#: al. 2021 (E3) as qml-benchmarks' ProjectedQuantumKernel builds it
#: (qbiocode.utils.qutils.heisenberg_feature_map): n features on an open chain of n + 1
#: qubits, reps = Trotter steps over the reference grid [1, 3, 5]. Entanglement is the
#: chain itself, so it is not a choice. Inputs are rescaled in-fold to [-pi/2, pi/2] (the
#: reference's MinMaxScaler; HEISENBERG_INPUT_RANGE), and bandwidth then multiplies the
#: evolution time: bandwidth = 3 t, so 1.0 is the reference default t = 1/3, and the
#: powers of two 1/64 .. 2 cover the reference grid t in {0.01, 0.1, 1} up to t = 2/3 --
#: at 48 features 2.0 is already ~50 rad per bond, far into the scrambling regime. 3 x 8
#: = 24 configurations, under the 30-trial budget, so the tuner tries every one.
#: Cost on aer_mps is small at any width: the bond dimension is at most 2**T (measured 2,
#: 4, 8, 16, 32 at 49 qubits), 0.03-1.2 s per row single-threaded.
HEISENBERG_SPACE = {
    "encoding": ["heisenberg"],
    "reps": [1, 3, 5],
    "entanglement": ["linear"],
    "bandwidth": [0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0],
}
#: [lo, hi] the heisenberg arms' inputs are MinMax-scaled to, fitted on each stage's
#: training rows (compute_qpl/compute_pqk input_range). +-pi/2, as the reference.
HEISENBERG_INPUT_RANGE = (-1.5707963267948966, 1.5707963267948966)
QUANTUM_SPACES = ("default", "wide", "heisenberg")

#: What a projection may measure. 'rdm1' is the shipped 3n single-qubit pool; the
#: rdm2 options need projection_backend, which these jobs then set.
MEASUREMENTS = ("rdm1", "rdm2_nn", "rdm2")
PROJECTION_ARMS = ("pqk", "qpl")


def _space_yaml(model, space):
    """``gridsearch_<model>_args: {...}`` for ``space``, one key per line."""
    rows = []
    for key, values in space.items():
        rows.append(f"'{key}': [{', '.join(repr(v) for v in values)}]")
    pad = " " * (len(f"gridsearch_{model}_args: ") + 1)
    return f"gridsearch_{model}_args: {{" + (",\n" + pad).join(rows) + "\n" + pad + "}\n"


def _top_level_keys(text):
    """The top-level keys a YAML fragment defines, in order: ``key:`` at column 0."""
    import re
    return re.findall(r"^([A-Za-z_][A-Za-z0-9_]*):", text, re.M)


def _drop_top_level_key(body, key):
    """``body`` without its top-level ``key:`` entry, and how many it removed.

    An entry runs from ``key:`` at column 0 to just before the next line that starts a
    new top-level key or a comment at column 0 -- which covers a flow mapping
    continued over several indented lines, the form every block here is written in.
    Comment lines directly above the entry are left in place: they describe the
    template's value, and the replacement carries its own.
    """
    import re
    pattern = re.compile(rf"^{re.escape(key)}:[^\n]*\n(?:[ \t]+[^\n]*\n)*", re.M)
    return pattern.subn("", body)


#: TabPFN's feature limit on the pinned v2 checkpoint (compute_tabpfn.TABPFN_MAX_FEATURES).
#: Copied rather than imported: the generator must not import the torch stack.
TABPFN_MAX_FEATURES = 500


def projection_width(qubits, measurement, quantum_space=None):
    """Columns a pqk/qpl projection has: 3n for rdm1, plus 9 per measured pair for rdm2.

    ``qubits`` is the feature count; the heisenberg space runs on one qubit more.
    """
    n = int(qubits) + (1 if quantum_space == "heisenberg" else 0)
    if measurement == "rdm2":
        return 3 * n + 9 * n * (n - 1) // 2
    if measurement == "rdm2_nn":
        return 3 * n + 9 * (n - 1)
    return 3 * n


#: Projection backends a manifest run may name for pqk/qpl (--projection-backend).
#: qbiocode.utils.projection.SUPPORTED_BACKENDS has more; these are the ones this
#: experiment uses. 'aer_mps' is the one that reaches 24 qubits; 'fourier' is the
#: CLASSICAL control -- the same angles, widths and heads, with no circuit
#: (qbiocode.utils.projection.FourierFeatureProjector).
PROJECTION_BACKENDS = ("statevector", "aer_mps", "fourier")

#: A 'fourier' job's search space. Encoding, reps and entanglement do not exist for a
#: classical Fourier map, so searching them would only re-score identical features; the
#: one knob is bandwidth, over the wide space's eight values so the control sees the
#: same input scales the quantum arm did.
FOURIER_SPACE = {
    "encoding": ["Z"],
    "reps": [1],
    "entanglement": ["linear"],
    "bandwidth": list(WIDE_QUANTUM_SPACE["bandwidth"]),
}


def parse_qpl_head_args(text):
    """``--qpl-head-args``: a JSON object ``{head: {setting: value or [candidates]}}``.

    None for no flag. Checked here so a typo fails at generation, not in 400 jobs.
    """
    import json

    if text is None:
        return None
    try:
        blocks = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--qpl-head-args is not valid JSON: {exc}") from exc
    if not isinstance(blocks, dict) or not all(isinstance(v, dict) for v in blocks.values()):
        raise ValueError("--qpl-head-args must be a JSON object of objects, as in "
                         '{"tabpfn": {"balance_probabilities": [true, false]}}')
    known = ("rf", "mlp", "svc", "lr", "xgb", "catboost", "tabpfn")
    unknown = sorted(set(blocks) - set(known))
    if unknown:
        raise ValueError(f"--qpl-head-args names unknown head(s) {unknown}; heads: {known}")
    return blocks


def parse_input_range(text):
    """``--input-range LO,HI``: the pair the projection arms' inputs are rescaled to.

    None for no flag. Checked here so a typo fails at generation, not in 400 jobs.
    """
    if text is None:
        return None
    parts = [p.strip() for p in text.split(",")]
    try:
        lo, hi = (float(p) for p in parts)
    except ValueError:
        raise ValueError(f"--input-range {text!r}: give two numbers LO,HI, e.g. 0,1") from None
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f"--input-range {text!r}: need finite LO < HI")
    return (lo, hi)


def quantum_variant_block(arms, *, quantum_space="default", measurement=None,
                          qpl_heads=None, qubits=None, projection_backend=None,
                          qpl_head_args=None, entanglement=None, input_range=None):
    """YAML a job appends to configure its projection arms, or "" when nothing changes.

    Empty for a run that sets none of these options and runs no qpl, so its configs stay
    byte-identical to a run without them (the rule feature_selection_block follows).
    Otherwise it writes, for each projection arm (pqk, qpl), an explicit search space --
    the wide one or the template's -- and qpl's downstream models.

    Args:
        arms (iterable): the job's quantum arms.
        quantum_space (str): 'default' (the template's values), 'wide', or 'heisenberg'
            (HEISENBERG_SPACE; needs projection_backend 'statevector' or 'aer_mps', and
            takes no --entanglement).
        measurement (str or None): fix the projection's measurement (rdm1, rdm2_nn,
            rdm2). Fixed rather than searched, one run per value, so "does the 2-RDM
            help" is a paired comparison on identical splits. None leaves it at the
            function default, rdm1, and out of the search.
        qpl_heads (list or None): qpl's downstream models (default catboost, tabpfn).
        projection_backend (str or None): the projector pqk/qpl run on, for every
            measurement. None keeps the old rule: rdm1 on the estimator path, the 2-RDM
            on the statevector. 'aer_mps' also removes 'full' from the entanglement
            search: an MPS cannot compress an all-to-all circuit, and at 16 qubits
            'full' already costs 75x 'linear' (ENTANGLEMENT_BY_BACKEND). 'fourier'
            replaces the circuit with classical Fourier features and searches only
            bandwidth (FOURIER_SPACE), whatever --quantum-space says.
        qpl_head_args (dict or None): qpl's per-head settings, written as
            qpl_args.classical_models_args -- e.g. {'tabpfn': {'balance_probabilities':
            [True, False]}}, which compute_qpl searches on the head's own folds.
        entanglement (list or None): restrict the entanglement search to these values, a
            subset of the space's own (after aer_mps drops 'full'). For wide MPS runs:
            'circular' wraps a gate from the last qubit to the first, which an MPS can
            only apply by swapping across the chain. At 48 qubits about 10% of the
            P/ZZ-circular trials ran past 3 h, against at most 0.3% elsewhere, and those
            2.3% of trials took 68% of all QPL hours. It must keep 'pairwise', the
            arms' default (trial 0): a default outside the choices is ADDED back to
            them by the tuner. None leaves the space as it was.
        input_range (tuple or None): ``(lo, hi)`` written into pqk_args and qpl_args:
            every stage MinMax-scales the arm's inputs to [lo, hi] on its own training
            rows before bandwidth multiplies them (compute_qpl/compute_pqk input_range).
            Fixed, never searched. For the Pauli maps, (0, 1) puts embedded (PCA/UMAP)
            coordinates on the scale the bandwidth grid assumes. Refused for
            'heisenberg', which fixes its own (HEISENBERG_INPUT_RANGE). None writes
            nothing, so a run without the flag is byte-identical to one before it.
            On its own it does NOT make the block non-empty: a default-space pqk job
            keeps the template's search (continuous log bandwidth pi/32 .. 2 pi, not
            DEFAULT_PROJECTION_SPACE's grid), and build_manifest_job adds the key to
            the template's pqk_args instead (_template_input_range).
    """
    proj = [a for a in arms if a in PROJECTION_ARMS]
    if not proj or (quantum_space == "default" and measurement is None
                    and qpl_heads is None and projection_backend is None
                    and entanglement is None and "qpl" not in proj):
        return ""
    heisenberg = quantum_space == "heisenberg"
    if input_range is not None:
        input_range = tuple(float(v) for v in input_range)
        if len(input_range) != 2 or not input_range[0] < input_range[1]:
            raise ValueError(f"input_range {input_range}: need (lo, hi) with lo < hi")
        if heisenberg:
            raise ValueError("--input-range does not apply to --quantum-space heisenberg, "
                             "which fixes its inputs to [-pi/2, pi/2]; drop it")
    if heisenberg:
        if projection_backend not in ("statevector", "aer_mps"):
            raise ValueError("--quantum-space heisenberg runs n features on n + 1 qubits, "
                             "which only the local projectors build: give "
                             "--projection-backend aer_mps (or statevector, small n)")
        if entanglement is not None:
            raise ValueError("--entanglement has no meaning for --quantum-space heisenberg, "
                             "whose chain is the Hamiltonian; drop it")
    base = dict(WIDE_QUANTUM_SPACE if quantum_space == "wide" else
                HEISENBERG_SPACE if heisenberg else DEFAULT_PROJECTION_SPACE)
    if projection_backend == "aer_mps":
        base["entanglement"] = [e for e in base["entanglement"] if e != "full"]
    fourier = projection_backend == "fourier"
    if entanglement is not None:
        if fourier:
            raise ValueError("--entanglement has no meaning on the 'fourier' backend, "
                             "which searches only bandwidth; drop it")
        outside = [e for e in entanglement if e not in base["entanglement"]]
        if outside or not entanglement:
            raise ValueError(f"--entanglement {','.join(entanglement)}: the values must be "
                             f"a non-empty subset of this search's "
                             f"{base['entanglement']}")
        if "pairwise" not in entanglement:
            raise ValueError("--entanglement must keep 'pairwise', the pqk/qpl default "
                             "(trial 0); a default outside the choices is added back to "
                             "them by the tuner")
        base["entanglement"] = [e for e in base["entanglement"] if e in entanglement]
    if fourier:
        base = {k: list(v) for k, v in FOURIER_SPACE.items()}
    # The arms' defaults (trial 0) must lie inside the space: see the measurement note
    # below -- a default outside the choices is ADDED to them.
    # heisenberg's trial 0 is the reference default: T = 5 at bandwidth 1 (t = 1/3).
    default_map = ("'encoding': Z, 'entanglement': 'linear', 'primitive': 'estimator', "
                   "'reps': 1" if fourier else
                   "'encoding': heisenberg, 'entanglement': 'linear', 'primitive': "
                   f"'estimator', 'reps': 5, 'input_range': {list(HEISENBERG_INPUT_RANGE)}"
                   if heisenberg else
                   "'encoding': ZZ, 'entanglement': 'pairwise', 'primitive': 'estimator', "
                   "'reps': 4")
    if input_range is not None:
        default_map += f", 'input_range': {list(input_range)}"
    out = ["",
           "# ---------------------------------------------------------------------------",
           "# Projection arms, as this run configured them: --quantum-space "
           f"{quantum_space}" + (f", --measurement {measurement}" if measurement else "")
           + (f", --entanglement {','.join(entanglement)}" if entanglement else ""),
           "# Appended after the template's quantum blocks, so these keys win.",
           "# ---------------------------------------------------------------------------"]
    if fourier:
        out += ["# --projection-backend fourier: the CLASSICAL CONTROL. No circuit is run. Each",
                "# input becomes the angle the 'Z' feature map would apply, and each measured",
                "# Pauli slot a Fourier feature of it (X cos, Y sin, Z cos 2x; two-body slots",
                "# the products), so the heads see a matrix of the quantum arm's width.",
                "# Only bandwidth is searched: nothing else exists for this map."]
    if heisenberg:
        out += ["# --quantum-space heisenberg: the Hamiltonian-evolution embedding (Huang et al.",
                "# 2021, E3; qml-benchmarks' ProjectedQuantumKernel). n features drive an open",
                "# chain of n + 1 qubits from a fixed random product state through reps",
                "# Trotter steps of exp(-i tau x_j (XX+YY+ZZ)_{j,j+1} / 2), tau = n / (3 reps).",
                "# The rdm1 projection is 3(n + 1) wide. input_range rescales the inputs to",
                "# [-pi/2, pi/2] on each stage's training rows; bandwidth = 3 x the reference",
                "# evolution time t. All 24 configurations are tried."]
    if input_range is not None:
        out += [f"# --input-range {input_range[0]:g},{input_range[1]:g}: pqk/qpl MinMax-scale "
                f"their inputs to [{input_range[0]:g}, {input_range[1]:g}]",
                "# on each stage's own training rows (no clipping) before bandwidth multiplies",
                "# them -- so embedded (PCA/UMAP) coordinates reach the feature map on the",
                "# scale the bandwidth grid assumes. Fixed in every trial and the refit."]
    if projection_backend:
        out += [f"# --projection-backend {projection_backend}: every measurement is projected",
                "# by qbiocode.utils.projection" + (
                    ", on Aer's matrix-product-state simulator. 'full' entanglement"
                    if projection_backend == "aer_mps" else "."),
                *(["# is out of the search (an MPS cannot compress it)."]
                  if projection_backend == "aer_mps" else []),
                f"projection_backend: '{projection_backend}'",
                "# The projector IS the simulator here, so the job's backend must be the",
                "# local noiseless one. compute_pqk/compute_qpl refuse a local projector",
                "# under 'mps_simulator' (Aer, which could carry a noise model the",
                "# projector would silently ignore), and every trial would fail.",
                "backend: 'statevector_simulator'"]
    elif measurement and measurement != "rdm1":
        out += ["# The 2-RDM is measured off the statevector, so the projection runs on the",
                "# local projector instead of the hand-built estimator path (which builds",
                "# single-qubit observables only). The two agree exactly on rdm1:",
                "# tests/test_projection_backend_wiring.py.",
                "projection_backend: 'statevector'"]
    # A fixed measurement has to be the arm's DEFAULT as well as its only search value.
    # The tuner enqueues the default config as trial 0 and, finding a default outside the
    # configured choices, ADDS it to them -- so a search list of ['rdm2'] over a default
    # of 'rdm1' quietly becomes a search over both, and an "rdm2 run" scores rdm1 trials
    # (and, on a short budget, reports rdm1 as the winner). Setting it in <arm>_args puts
    # trial 0 on the fixed value too, so every trial of the run measures the same thing.
    fixed_m = f", 'measurement': '{measurement}'" if measurement else ""
    for arm in proj:
        space = dict(base)
        if measurement:
            space["measurement"] = [measurement]
        out.append(_space_yaml(arm, space).rstrip("\n"))
    if "pqk" in proj and (measurement or fourier or heisenberg or input_range is not None):
        out += [f"pqk_args: {{{default_map}{fixed_m}}}"]
    if "qpl" in proj:
        heads = list(qpl_heads or ("catboost", "tabpfn"))
        # A head the job cannot run is left OUT of the YAML rather than dropped at run
        # time. compute_qpl would drop it anyway (> TABPFN_MAX_FEATURES), but then the
        # job writes fewer rows than its YAML names, status.py counts it partial for
        # ever, and every resubmission refits it. Leaving it out keeps the YAML, the
        # rows and the completeness count in agreement.
        width = (projection_width(qubits, measurement, quantum_space)
                 if qubits is not None else None)
        if width is not None and "tabpfn" in heads and width > TABPFN_MAX_FEATURES:
            heads = [h for h in heads if h != "tabpfn"]
            out += [f"# tabpfn left out: {measurement or 'rdm1'} on {qubits} qubits is "
                    f"{width} features, past its "
                    f"{TABPFN_MAX_FEATURES}-feature limit"]
            if not heads:
                raise ValueError(f"qpl: no head can run on {qubits} qubits at "
                                 f"{measurement}; name a head with --qpl-heads")
        head_args = {h: a for h, a in (qpl_head_args or {}).items() if h in heads}
        extra = ([f"           'classical_models_args': {head_args!r},"] if head_args else [])
        if head_args:
            out += ["# --qpl-head-args: per-head settings. For tabpfn a list is searched on the",
                    "# head's own folds (compute_qpl._split_tabpfn_settings)."]
        out += ["# qpl's downstream models, each its own results row (qpl_<model>). The",
                "# projection is computed once per trial and shared by all of them.",
                f"qpl_args: {{{default_map}{fixed_m},",
                *extra,
                f"           'classical_models': [{', '.join(repr(h) for h in heads)}]}}"]
    return "\n".join(out) + "\n"


def _manifest_protocol(body, *, run_id, split_dir, iteration, repeat, fold, n_trials,
                       qnn_readout, n_features=None):
    """The protocol keys of a manifest-mode job, edited into a split-layout config body.

    ``iteration``, ``repeat`` and ``fold`` are one split, or equal-length lists of the
    splits the job runs in turn."""
    import re

    its = [iteration] if isinstance(iteration, int) else list(iteration)
    body = _swap(body, "## Generated by generate_pilot_configs.py --layout split --",
                 f"## Generated by generate_pilot_configs.py --split-mode manifest "
                 f"--run-id {run_id} --")
    start = body.index("# Train/test protocol\n")
    end = re.search(r"^cross_validation: 5[^\n]*\n", body, re.M).end()
    body = body[:start] + textwrap.dedent(f"""\
        # Train/test protocol: split_mode manifest
        # ---------------------------------------------------------------------------
        # The outer splits are read, not drawn: split_dir holds one frozen manifest per
        # dataset, <dataset id>.json (benchmark/make_splits.py), a repeated stratified
        # K-fold whose every record also names its validation rows (the next fold's test
        # rows). qprofiler refuses the CSV unless it is the file the manifest's sha256 pins.
        # Each split has a global iteration = repeat * k + fold + 1, and this job runs the
        # ones in `splits` ({_splits_phrase(iteration, repeat, fold)}). Each trial is fit on the
        # training rows minus the validation rows and scored on the validation rows; the
        # best-validation config is refit on all the training rows and tested once. So
        # test_size, iter, stratify, validation_split and cross_validation do not apply.
        split_mode: manifest
        split_dir: '{split_dir}'
        splits: [{", ".join(str(i) for i in its)}]
        # Feature scaling. Options: ['True'] or true (MinMaxScaler), 'StandardScaler',
        # 'MinMaxScaler', 'None'/false. Fit on the rows a stage trains on (the fit rows
        # while tuning, the training rows for the final fit), never on validation or test.
        scaling: ['True']
        """) + feature_selection_block(n_features) + body[end:]
    body = _swap(body, textwrap.dedent("""\
        # Trials per classical model. Automatically reduced to the size of the search space
        # when that space is finite, so a small block does not waste trials re-sampling.
        n_trials: 50
        """), textwrap.dedent(f"""\
        # Trials per model, classical and quantum alike, trial 0 being the configured
        # defaults. Reduced to the size of the search space when that space is finite
        # (pqk's all-list grid is; a space with a numeric range never is).
        n_trials: {n_trials}
        """))
    body, n = re.subn(r"# Trials per quantum model\. Together with freeze_quantum_params "
                      r"below, this is the\n# dominant term[^\n]*\nn_trials_quantum: \d+\n",
                      f"# The same budget as n_trials: one budget for every arm.\n"
                      f"n_trials_quantum: {n_trials}\n", body)
    assert n == 1, "the template's n_trials_quantum block moved"
    start = body.index("# Tune once, on iteration 0,")
    end = body.index("freeze_quantum_params: True\n") + len("freeze_quantum_params: True\n")
    body = body[:start] + (
        "# Off: every split tunes every arm afresh on its own validation rows. Reusing one\n"
        "# split's parameters in another would let its test rows choose them.\n"
        "freeze_quantum_params: False\n") + body[end:]
    body = _swap(body, "# Where the frozen parameters are cached. Per-config, so two configs cannot "
                       "collide.\n# The cache key includes the backend, so switching simulators "
                       "re-tunes instead of\n# silently reusing parameters chosen on a different "
                       "one.\n",
                 "# The frozen-parameter cache: unused while freeze_quantum_params is False, and\n"
                 "# per-job all the same, so no two jobs could ever share one.\n")
    body = _swap(body, "seed: 42          # classical RNG: splits, model init, tuner sampling\n",
                 "seed: 42          # classical RNG: model init, tuner sampling (the splits are "
                 "the manifest's)\n")
    assert not re.search(r"^(iter|test_size|freeze_quantum_params: True)", body, re.M)
    if qnn_readout != "tune":
        body = _swap(body, "           'ansatz_type': 'amp'\n           }\nqsvc_args:",
                     f"           'ansatz_type': 'amp',\n           'readout': '{qnn_readout}'\n"
                     f"           }}\nqsvc_args:")
    space = "['global', 'local']" if qnn_readout == "tune" else f"['{qnn_readout}']"
    body = _swap(body, "gridsearch_qnn_args: {'encoding': ['Z', 'ZZ'],",
                 "#   readout is qnn's observable: 'global' Z on every qubit, 'local' Z on qubit 0\n"
                 "#   only (VQC's model). A one-element list pins it.\n"
                 "gridsearch_qnn_args: {'encoding': ['Z', 'ZZ'],")
    body = _swap(body, "                      'primitive': ['estimator'],\n",
                 f"                      'primitive': ['estimator'],\n"
                 f"                      'readout': {space},\n")
    return body


def build_manifest_job(idx, total, ds, emb, group, classical, quantum, iteration, repeat,
                       fold, *, run_root, run_id, split_dir, n_trials, qnn_readout,
                       embedding_cache, why, embed_above=EMBEDDING_MIN_FEATURES,
                       projection_backend=None,
                       n_features=None, quantum_space="default", measurement=None,
                       qpl_heads=None, qpl_head_args=None, entanglement=None,
                       input_range=None):
    """(name, body) of one manifest-mode job: ``group`` of dataset ``ds`` (curated_dataset's
    dict) on embedding ``emb``, split ``iteration`` -- or, with lists for ``iteration``,
    ``repeat`` and ``fold``, on those splits in turn (--splits-per-job)."""
    name = manifest_job_name(ds["id"], emb, iteration, group)
    rundir = os.path.join(run_root, ds["id"])
    job = dict(zip(JOB_TOKENS, (
        name, f"['{emb}']", str(list(classical)), str(list(quantum)),
        os.path.join(rundir, "quantum_tuned_params", name),
        os.path.join(rundir, "kernels", name))))
    title = (f"RUN {run_id}, DATASET {idx:02d} of {total} -- {ds['folder']}/{ds['csv']} -- "
             f"ONE JOB: {group} on embedding '{emb}', {_splits_phrase(iteration, repeat, fold)}")
    _, body = build(idx, ds["folder"], ds["csv"], ds["rows"], ds["feats"], why,
                    runs_dir=run_root, embedding_cache=embedding_cache, job=job, title=title,
                    embed_above=embed_above)
    body = _manifest_protocol(body, run_id=run_id, split_dir=split_dir, iteration=iteration,
                              repeat=repeat, fold=fold, n_trials=n_trials,
                              qnn_readout=qnn_readout, n_features=n_features)
    _, qubits, _ = backend_for(ds["feats"], embed_above)
    block = quantum_variant_block(quantum, quantum_space=quantum_space,
                                  measurement=measurement, qpl_heads=qpl_heads,
                                  qubits=qubits, projection_backend=projection_backend,
                                  qpl_head_args=qpl_head_args, entanglement=entanglement,
                                  input_range=input_range)
    if block:
        # REPLACE the template's entries for these keys rather than append after them.
        # A second gridsearch_pqk_args is legal YAML -- the later wins -- but qprofiler
        # loads configs through OmegaConf, which REFUSES a duplicate key ("found
        # duplicate key gridsearch_pqk_args"), so an appended block made every pqk job
        # unloadable. qpl escaped only because the template defines no qpl keys.
        for key in _top_level_keys(block):
            body, _ = _drop_top_level_key(body, key)
        # Before the output section, so the hydra block stays last.
        marker = "# ---------------------------------------------------------------------------\n# Output location."
        assert body.count(marker) == 1, "template changed: no single output-location banner"
        body = body.replace(marker, block.lstrip("\n") + "\n" + marker)
        keys = _top_level_keys(body)
        dupes = sorted({k for k in keys if keys.count(k) > 1})
        assert not dupes, f"{name}: duplicate top-level key(s) {dupes} -- OmegaConf refuses them"
    if input_range is not None:
        # qsvc always takes it from the template's qsvc_args (not a projection arm); pqk
        # only when the block left the template's pqk_args in place (default space, no
        # other option) -- otherwise the block's own pqk_args already carries it.
        written = _top_level_keys(block) if block else []
        for arm in ("pqk", "qsvc"):
            if arm in quantum and f"{arm}_args" not in written:
                body = _template_input_range(body, arm, input_range)
    return name, body


def _template_input_range(body, arm, input_range):
    """Add ``input_range`` to the template's ``<arm>_args``, its other values untouched.

    For qsvc (not a projection arm, so never in quantum_variant_block) and for a pqk job
    whose search the block leaves as the template's. Under split_mode: manifest an
    unsearched <arm>_args key is fixed for every trial and the refit
    (compute_fold.fold_fixed), which is how the rescale reaches the kernel.
    """
    key = f"\n{arm}_args: {{"
    if body.count(key) != 1:
        raise ValueError(f"template changed: expected one top-level {arm}_args mapping")
    lo, hi = (float(v) for v in input_range)
    note = (f"\n# --input-range {lo:g},{hi:g}: {arm} MinMax-scales its inputs to [{lo:g}, {hi:g}] on "
            "each stage's own\n# training rows (no clipping) before bandwidth multiplies them.")
    indent = " " * (len(key) - 1)
    return body.replace(key, f"{note}{key}'input_range': {[lo, hi]},\n{indent}", 1)


def curated_ids(datasets_root):
    """Every curated dataset id under ``datasets_root``: directories holding a meta.yaml."""
    return sorted(d for d in os.listdir(datasets_root)
                  if os.path.isfile(os.path.join(datasets_root, d, "meta.yaml")))


def read_datasets_file(path):
    """Dataset names from ``--datasets-file``: a CSV with a ``dataset_id`` column (e.g. a
    curated inventory.csv or a frozen membership list), or one name per line, '#' starting
    a comment. Order is kept; blank lines are skipped."""
    import csv as _csv

    with open(path, newline="") as fh:
        text = fh.read()
    first = text.splitlines()[0] if text.strip() else ""
    if "dataset_id" in [c.strip() for c in first.split(",")]:
        return [r["dataset_id"].strip() for r in _csv.DictReader(text.splitlines())
                if r.get("dataset_id", "").strip()]
    names = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.append(line)
    return names


def main_manifest(ap, args):
    """--split-mode manifest: write one job per (dataset, iteration, embedding, group) under
    <runs-dir>/<run-id>/, and its MANIFEST.tsv."""
    import re

    if not args.run_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", args.run_id):
        ap.error("--split-mode manifest needs --run-id: letters, digits, '.' and '-' "
                 "(it goes into job names and paths)")
    for flag in ("split_dir", "datasets_root"):
        if not getattr(args, flag) or not os.path.isdir(getattr(args, flag)):
            ap.error(f"--split-mode manifest needs --{flag.replace('_', '-')}, an existing "
                     f"directory (got {getattr(args, flag)!r})")
    if args.n_trials < 2:
        ap.error(f"--n-trials must be at least 2 to be a search at all, got {args.n_trials}")
    global N_COMPONENTS
    if args.n_components < 2:
        ap.error(f"--n-components must be at least 2, got {args.n_components}")
    N_COMPONENTS = args.n_components
    # A dataset is embedded when it has MORE than --embed-above features, so the narrowest
    # one embedded has embed_above + 1. An embedding cannot widen it: PCA has at most as
    # many components as features.
    if args.embed_above + 1 < N_COMPONENTS:
        ap.error(f"--embed-above must be at least {N_COMPONENTS - 1}: the embedding has "
                 f"{N_COMPONENTS} components, and PCA cannot produce more components than "
                 f"a dataset has features (the narrowest embedded dataset has "
                 f"--embed-above + 1); got {args.embed_above}")
    split_dir = os.path.abspath(args.split_dir)
    datasets_root = os.path.abspath(args.datasets_root)
    run_root = os.path.abspath(os.path.join(args.runs_dir or RUNS_CV_DIR, args.run_id))
    # Run-local unless --embedding-cache says otherwise: a manifest-mode file must never
    # land in (or be read from) the directory another run's jobs read.
    cache = (os.path.join(run_root, "embeddings") if args.embedding_cache is None
             else (os.path.abspath(args.embedding_cache) if args.embedding_cache else None))
    try:
        wanted = parse_splits(args.splits)
        models = ([m.strip() for m in args.models.split(",") if m.strip()]
                  if args.models else None)
        qpl_heads = ([h.strip() for h in args.qpl_heads.split(",") if h.strip()]
                     if args.qpl_heads else None)
        if qpl_heads is not None and not qpl_heads:
            raise ValueError("--qpl-heads names no model")
        qpl_head_args = parse_qpl_head_args(args.qpl_head_args)
        entanglement = ([e.strip() for e in args.entanglement.split(",") if e.strip()]
                        if args.entanglement is not None else None)
        if entanglement is not None:
            # Checked against a real space now, so a bad list fails at generation and not
            # in 400 jobs; each job re-checks against its own space when it is built.
            quantum_variant_block(["pqk"], quantum_space=args.quantum_space,
                                  projection_backend=args.projection_backend,
                                  entanglement=entanglement)
        input_range = parse_input_range(args.input_range)
        if input_range is not None:
            quantum_variant_block(["pqk"], quantum_space=args.quantum_space,
                                  projection_backend=args.projection_backend,
                                  input_range=input_range)
        emb_keep = ([e.strip() for e in args.embeddings.split(",") if e.strip()]
                    if args.embeddings is not None else None)
        if emb_keep is not None and (not emb_keep or set(emb_keep) - {"pca", "umap"}):
            raise ValueError(f"--embeddings {args.embeddings!r}: name pca, umap or both")
        groups = model_groups(models)
        walls = parse_wall(args.wall, [g for g, _, _ in groups])
        per_job = parse_splits_per_job(args.splits_per_job, [g for g, _, _ in groups])
    except ValueError as exc:
        ap.error(str(exc))
    cm = _load_cost_model() if "auto" in walls.values() else None
    if args.datasets is not None and args.datasets_file is not None:
        ap.error("--datasets and --datasets-file are alternatives; give one")
    explicit = args.datasets is not None or args.datasets_file is not None
    every = args.datasets is not None and args.datasets.strip() == "all"
    if every:
        # Every curated dataset; one without a manifest is skipped (and said so), since
        # 'all' asks for what exists rather than naming datasets that must.
        names = curated_ids(datasets_root)
    elif args.datasets_file is not None:
        if not os.path.isfile(args.datasets_file):
            ap.error(f"--datasets-file {args.datasets_file!r} does not exist")
        names = read_datasets_file(args.datasets_file)
        if not names:
            ap.error(f"--datasets-file {args.datasets_file!r} names no dataset")
    elif explicit:
        names = [d.strip() for d in args.datasets.split(",") if d.strip()]
    else:
        names = [csv[:-4] for _, csv, _, _, _ in DATASETS]
    why_by_name = {csv[:-4]: why for _, csv, _, _, why in DATASETS}
    # The pilot set names its source by folder, so a name curated from two sources
    # ('sonar': libsvm__sonar and pmlb__sonar) resolves to the one the pilot ran.
    source_id = {csv[:-4]: f"{folder[:-len('_data')]}__{csv[:-4]}"
                 for folder, csv, _, _, _ in DATASETS if folder.endswith("_data")}

    chosen, seen = [], set()
    for name in names:
        try:
            dataset_id = (source_id[name] if not explicit and name in source_id
                          and os.path.isfile(os.path.join(datasets_root, source_id[name],
                                                          f"{source_id[name]}.csv"))
                          else resolve_dataset(name, datasets_root))
        except ValueError as exc:
            ap.error(str(exc))
        if dataset_id in seen:
            # 'spect,pmlb__spect': one dataset, so one set of jobs (two would share paths).
            print(f"skipping {name}: {dataset_id} is already selected")
            continue
        if dataset_id is None:
            if explicit:
                ap.error(f"dataset {name!r} is not in {datasets_root} (neither an id nor a "
                         f"unique '__{name}' suffix)")
            print(f"skipping {name}: not curated under {datasets_root}")
            continue
        manifest = read_split_manifest(split_dir, dataset_id)
        if manifest is None:
            print(f"skipping {dataset_id}: no manifest {dataset_id}.json in {split_dir}")
            continue
        ds = curated_dataset(dataset_id, datasets_root)
        if args.min_features and ds["feats"] < args.min_features:
            print(f"skipping {dataset_id}: {ds['feats']} features, below --min-features "
                  f"{args.min_features}")
            continue
        if manifest["sha256"] and ds["sha256"] and manifest["sha256"] != ds["sha256"]:
            ap.error(f"{dataset_id}: the manifest pins sha256 {manifest['sha256'][:12]}..., "
                     f"meta.yaml says {ds['sha256'][:12]}...: not the same file")
        its = list(manifest["splits"]) if wanted == "all" else wanted
        absent = [i for i in its if i not in manifest["splits"]]
        if absent:
            ap.error(f"{dataset_id}: its manifest has no split {absent[0]} (it has "
                     f"{min(manifest['splits'])}-{max(manifest['splits'])})")
        why = why_by_name.get(name, why_by_name.get(dataset_id.split("__")[-1],
                                                    "curated dataset"))
        chosen.append((ds, manifest, its, why))
        seen.add(dataset_id)
    if not chosen:
        ap.error("no dataset left to generate (see the skip messages above)")

    os.makedirs(run_root, exist_ok=True)
    # The run tree is the generator's: drop every dataset directory's YAMLs, not only the
    # chosen ones', so a regeneration with fewer datasets leaves nothing for status.py to
    # count. As in the split layout, the YAMLs at the top are ours, the run output is not.
    for sub in sorted(os.listdir(run_root)):
        ds_dir = os.path.join(run_root, sub)
        if os.path.isdir(ds_dir):
            for stale in sorted(os.listdir(ds_dir)):
                if stale.endswith((".yaml", ".yml")):
                    os.remove(os.path.join(ds_dir, stale))
    sel = {"sel_datasets": ("all" if every else f"file:{os.path.abspath(args.datasets_file)}"
                            if args.datasets_file else ",".join(ds["id"] for ds, *_ in chosen)),
           "sel_models": ",".join(g for g, _, _ in groups),
           "sel_splits": str(args.splits)}
    rows, overrun = [], []
    for idx, (ds, manifest, its, why) in enumerate(chosen, start=1):
        ds_dir = os.path.join(run_root, ds["id"])
        os.makedirs(ds_dir, exist_ok=True)
        # The embedding rule is the default mode's, at --embed-above: backend_for on the width.
        backend, qubits, embeddings = backend_for(ds["feats"], args.embed_above)
        bk = "mps" if backend == "mps_simulator" else "sv"
        embs = ast.literal_eval(embeddings)
        if emb_keep is not None and embs != ["none"]:
            embs = [e for e in embs if e in emb_keep]
        for emb in embs:
            for group, classical, quantum in groups:
                for chunk in chunk_splits(its, per_job[group]):
                    reps = [manifest["splits"][i][0] for i in chunk]
                    folds = [manifest["splits"][i][1] for i in chunk]
                    one = len(chunk) == 1
                    iteration = chunk[0] if one else chunk
                    name, body = build_manifest_job(
                        idx, len(chosen), ds, emb, group, classical, quantum, iteration,
                        reps[0] if one else reps, folds[0] if one else folds,
                        run_root=run_root, run_id=args.run_id, split_dir=split_dir,
                        n_trials=args.n_trials, qnn_readout=args.qnn_readout,
                        embedding_cache=cache, why=why, embed_above=args.embed_above,
                        n_features=args.n_features, quantum_space=args.quantum_space,
                        measurement=args.measurement, qpl_heads=qpl_heads,
                        projection_backend=args.projection_backend,
                        qpl_head_args=qpl_head_args, entanglement=entanglement,
                        input_range=input_range)
                    path = os.path.join(ds_dir, f"{name}.yaml")
                    with open(path, "w") as fh:
                        fh.write(body)
                    exp_h = bound_h = None
                    wall, extrapolated = walls[group], ""
                    if cm is not None:
                        exp_h = cm.manifest_job_hours(group, bk, qubits, ds["rows"],
                                                      k=manifest["k"], n_trials=args.n_trials,
                                                      n_splits=len(chunk),
                                                      quantum_space=args.quantum_space,
                                                      measurement=args.measurement)
                        extrapolated = ("yes" if cm.manifest_extrapolated(bk, qubits, ds["rows"],
                                                                     group=group) else "")
                        if wall == "auto":
                            wall, capped = cm.auto_wall(exp_h)
                            if capped:
                                overrun.append((name, exp_h))
                        h, m = wall.split(":")
                        bound_h = round(int(h) + int(m) / 60, 2)
                        exp_h = round(exp_h, 3)
                    rows.append({
                        "config": name, "dataset": ds["id"], "embedding": emb,
                        "model": group, "arm": "quantum" if quantum else "classical",
                        "backend": backend, "qubits": qubits, "rows": ds["rows"],
                        "n_trials_quantum": args.n_trials, "iter": 1, "exp_h": exp_h,
                        "bound_h": bound_h, "yaml": path, "split_mode": "manifest",
                        "iteration": ";".join(map(str, chunk)),
                        "repeat": ";".join(map(str, reps)), "fold": ";".join(map(str, folds)),
                        "group": group, "run_id": args.run_id, "wall": wall,
                        "models": ",".join(classical + quantum), "n_trials": args.n_trials,
                        "qnn_readout": args.qnn_readout, **sel, "split_dir": split_dir,
                        "datasets_root": datasets_root,
                        "manifest_sha256": manifest["sha256"] or "",
                        "n_splits": len(chunk), "cost_extrapolated": extrapolated,
                        "embed_above": args.embed_above})
        print(f"{ds['id']:32s} {backend:22s} {qubits:3d} qubits  {embeddings:>16s}  "
              f"splits {','.join(map(str, its))}")
    cols = MANIFEST_COLUMNS + MANIFEST_MODE_COLUMNS
    mpath = os.path.join(run_root, "MANIFEST.tsv")
    with open(mpath, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for row in rows:
            fh.write("\t".join("" if row[c] is None else str(row[c]) for c in cols) + "\n")
    per_group = {g: sum(r["group"] == g for r in rows) for g, _, _ in groups}

    def wall_text(g):
        ws = sorted({r["wall"] for r in rows if r["group"] == g},
                    key=lambda w: tuple(int(x) for x in w.split(":")))
        return ws[0] if len(ws) == 1 else f"{ws[0]}-{ws[-1]} (auto)"

    print(f"\n{len(rows)} jobs written under {run_root} ({len(chosen)} datasets; "
          + ", ".join(f"{g} {n} at -W {wall_text(g)}" for g, n in per_group.items())
          + f"); manifest: {mpath}")
    if cm is not None:
        total = sum(r["exp_h"] for r in rows)
        slow = max(rows, key=lambda r: r["exp_h"])
        n_ext = sum(bool(r["cost_extrapolated"]) for r in rows)
        print(f"expected (cost model): {total:.1f} core-h in all; slowest job "
              f"{slow['config']} {slow['exp_h']:.2f} h (wall {slow['wall']}); "
              f"{n_ext} of {len(rows)} jobs priced outside the calibrated rows/widths")
    if overrun:
        print(f"!! {len(overrun)} jobs are expected to need more than the "
              f"{cm.AUTO_WALL_MAX_H:g} h queue limit even at their capped wall, e.g. "
              + ", ".join(f"{n} ({h:.0f} h)" for n, h in overrun[:5])
              + ": split them over fewer splits per job, embed the dataset, or drop it")
    print(f"n_trials {args.n_trials} per arm, qnn readout {args.qnn_readout}, embedding "
          f"cache {cache}")
    print(f"LSF job names: {JOB_NAME_PREFIX}{args.run_id}_<config>.  Next:  "
          f"DRY=1 RUNS={run_root} ./submit_runs.sh")


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Appends each flag's default, except where the help names the real one itself.

    A flag whose default depends on other flags is declared with ``default=None`` and
    resolved in main; its help states the effective default, so '(default: None)'
    after it would contradict it.
    """

    def _get_help_string(self, action):
        if action.default is None and "default" in (action.help or ""):
            return action.help
        return super()._get_help_string(action)


def main():
    ap = argparse.ArgumentParser(
        description="Generate one qprofiler config per pilot dataset.",
        formatter_class=_HelpFormatter,
    )
    # The pilot exists to catch plumbing failures, so it runs at 5 resamples. The full
    # benchmark runs at 10: the intervals come out ~28% narrower for twice the compute.
    ap.add_argument("--iter", type=int, default=ITER_DEFAULT, dest="n_iter",
                    help="independent train/test resamples per dataset")
    ap.add_argument("--test-size", type=float, default=TEST_SIZE_DEFAULT,
                    help="test fraction; see the rationale in the template")
    # Deadline knob. Per-arm cost is (n_trials_quantum + iter) fits, so this scales the
    # run almost linearly while --iter barely moves it. Lower this to fit a wall, not
    # --iter: the resamples are what the t-test's degrees of freedom are made of.
    ap.add_argument("--n-trials-quantum", type=int, default=N_TRIALS_QUANTUM_DEFAULT,
                    dest="n_trials_quantum",
                    help="optuna trials per quantum model; sets the wall clock")
    # Deadline mode. The 12 datasets run as independent LSF jobs, so the pilot's wall
    # clock is the SLOWEST job, not the total -- dropping datasets buys nothing. What does
    # buy time is giving each dataset the largest trial budget that fits, which differs by
    # two orders of magnitude across this list: colon_cancer is 62 rows and wdbc is 569,
    # and qsvc cost is quadratic in rows. A global budget would have to be set by wdbc and
    # would starve the other eleven for nothing.
    ap.add_argument("--budget-hours", type=float, default=None,
                    help="per-job wall-clock budget; picks n_trials_quantum per dataset "
                         "from the measured cost model and overrides --n-trials-quantum")
    # Off by default because the shipped pilot was sized without it: the budget is checked
    # against the kernel arms' ZZ/linear price, which the whole encoding x entanglement grid
    # exceeds by 10-17% at 8-13 qubits (cost_model.grid_factor). The table prints both.
    ap.add_argument("--price-grid", action="store_true",
                    help="check --budget-hours against the search grid's expected cost "
                         "instead of its ZZ/linear price")
    ap.add_argument("--config-dir", default=CONFIG_DIR,
                    help="where to write the YAMLs (--layout combined)")
    # Same experiment, finer jobs: see the module docstring. The trial budget is chosen
    # exactly as for the combined layout -- including its x n_embeddings -- so a split
    # config differs from its combined parent only in model, embedding, n_jobs and paths.
    ap.add_argument("--layout", choices=("combined", "split"), default="combined",
                    help="one job per dataset, or one per (dataset, embedding, model)")
    ap.add_argument("--runs-dir", default=None,
                    help="root of the per-dataset directories (--layout split; default "
                         f"{RUNS_DIR}), or of the run trees (--split-mode manifest; default "
                         f"{RUNS_CV_DIR})")
    ap.add_argument("--self-contained", action="store_true",
                    help="--layout split: write each job as one full config, instead of a "
                         f"job file over its dataset's {PROTOCOL}.yaml")
    ap.add_argument("--embedding-cache", default=None, metavar="DIR",
                    help="where the jobs read their embedded features, written by the "
                         "submit script before it submits; '' writes null, so each job "
                         f"embeds for itself (default {EMBEDDING_CACHE_DIR}; under "
                         "--split-mode manifest, <runs-dir>/<run-id>/embeddings)")
    # The fold protocol. Everything below is manifest mode only; see main_manifest.
    fold = ap.add_argument_group(
        "--split-mode manifest",
        "one job per (dataset, split, embedding, group) over frozen split manifests; "
        "every flag here but --split-mode is refused in internal mode")
    fold.add_argument("--split-mode", choices=SPLIT_MODES, default="internal",
                      help="internal: qprofiler draws its own splits (the pilot's configs); "
                           "manifest: every job runs one split of <split-dir>/<id>.json")
    fold.add_argument("--split-dir", default=None,
                      help="the directory of <dataset id>.json manifests (make_splits.py)")
    fold.add_argument("--datasets-root", default=None,
                      help="the curated tree, <root>/<id>/<id>.csv + meta.yaml (curate.py); "
                           "a pilot-local copy works as well as benchmark/datasets")
    fold.add_argument("--run-id", default=None,
                      help="names this run: its tree <runs-dir>/<run-id>/ and its LSF jobs "
                           f"{JOB_NAME_PREFIX}<run-id>_<config> (required)")
    fold.add_argument("--n-trials", type=int, default=None,
                      help=f"trials per arm, trial 0 = defaults (default {N_TRIALS_DEFAULT})")
    fold.add_argument("--wall", default=None,
                      help="LSF -W per job, a kill limit: one H:MM, 'auto', or per group, e.g. "
                           "'classical=0:45,qsvc=2:00,pqk=2:00,qnn=4:00' ('*=H:MM' for the "
                           "rest). 'auto' sets each job's wall from the calibrated cost model "
                           "(rows, qubits, backend, n_trials, splits in the job): 3x the "
                           "expected time + 15 min, 0:30-72:00, and fills MANIFEST.tsv exp_h "
                           f"and bound_h (default {WALL_DEFAULT})")
    fold.add_argument("--datasets", default=None,
                      help="comma-separated pilot names ('spect') or curated ids "
                           "('pmlb__spect'), or 'all' for every curated dataset under "
                           "--datasets-root that has a manifest; default: the pilot set, each "
                           "from its pilot source folder, skipping what is not curated or has "
                           "no manifest")
    fold.add_argument("--datasets-file", default=None,
                      help="the datasets to run, from a file: a CSV with a dataset_id column "
                           "(a curated inventory.csv or a frozen membership list) or one name "
                           "per line ('#' comments); instead of --datasets")
    fold.add_argument("--splits-per-job", default=None,
                      help="outer splits per job: one count or 'all', or per group, e.g. "
                           "'classical=all,*=1' (a classical job takes minutes per split, so "
                           "batching it cuts the job count; default 1)")
    fold.add_argument("--models", default=None,
                      help="comma-separated arms; the classical group stays whole unless "
                           "classical arms are named (default: qsvc, pqk and the classical "
                           "group; add qnn or vqc by naming them, e.g. qsvc,pqk,qnn)")
    fold.add_argument("--n-components", type=int, default=N_COMPONENTS, metavar="D",
                      help=f"width of the pca/umap embedding, i.e. the qubit count of an "
                           f"embedded dataset (default {N_COMPONENTS}). Past "
                           f"{STATEVECTOR_MAX_QUBITS} the embedded jobs run on MPS; "
                           "--embed-above must then be at least D-1")
    fold.add_argument("--min-features", type=int, default=None, metavar="P",
                      help="skip datasets with fewer than P raw features (e.g. 14 keeps "
                           "only the widths the statevector band does not already cover)")
    fold.add_argument("--projection-backend", choices=PROJECTION_BACKENDS, default=None,
                      help="the projector pqk/qpl run on, for every measurement. aer_mps "
                           "(Aer matrix-product state) is what reaches 24 qubits, and drops "
                           "'full' from the entanglement search")
    fold.add_argument("--embed-above", type=int, default=EMBEDDING_MIN_FEATURES,
                      help="embed (pca and umap, to --n-components) every dataset with more "
                           f"features than this (default {EMBEDDING_MIN_FEATURES}, which "
                           "leaves 14-20 features on MPS; 13 embeds every width the "
                           "statevector cannot take)")
    fold.add_argument("--n-features", type=int, default=None, metavar="N",
                      help="keep the top N columns by variance, selected INSIDE each "
                           "training fold and applied to its held-out side, before "
                           "scaling and before any embedding. Omitted entirely by "
                           "default, which leaves the configs (and so an existing "
                           "embedding cache) byte-identical to a run without this flag. "
                           "For wide omics data: --n-features 5000 keeps a variance "
                           "panel and --embed-above still decides whether what survives "
                           "is embedded, so '5000 then PCA to 8' and 'top 16 genes "
                           "unembedded' are both reachable. The kept columns differ per "
                           "split and are recorded in the selected_features/ sidecar")
    fold.add_argument("--quantum-space", choices=QUANTUM_SPACES, default="default",
                      help="pqk/qpl search space. 'wide' searches encoding Z/ZZ/P, reps "
                           "1-6, entanglement linear/full/pairwise/circular and 8 "
                           "bandwidths pi/64..pi (480 configurations; see "
                           "WIDE_QUANTUM_SPACE). 'heisenberg' is the Hamiltonian-"
                           "evolution embedding on n + 1 qubits, Trotter steps 1/3/5 x 8 "
                           "bandwidths (HEISENBERG_SPACE; needs --projection-backend "
                           "aer_mps or statevector). Default leaves the template's")
    fold.add_argument("--measurement", choices=MEASUREMENTS, default=None,
                      help="what pqk/qpl measure: rdm1 (3n single-qubit Paulis, the "
                           "shipped projection), rdm2_nn (+ the 9 correlators of each "
                           "neighbouring pair) or rdm2 (+ every pair). FIXED for the run, "
                           "not searched -- run one --run-id per value so the comparison "
                           "is paired. rdm2* sets projection_backend: statevector")
    fold.add_argument("--qpl-heads", default=None, metavar="M1,M2",
                      help="qpl's downstream models, comma-separated (default "
                           "catboost,tabpfn); each is its own results row qpl_<model>")
    fold.add_argument("--qpl-head-args", default=None, metavar="JSON",
                      help="qpl's per-head settings as JSON, written to "
                           "qpl_args.classical_models_args, e.g. "
                           "'{\"tabpfn\": {\"balance_probabilities\": [true, false]}}'. "
                           "For tabpfn a list is searched on the head's own folds")
    fold.add_argument("--entanglement", default=None, metavar="E1,E2",
                      help="restrict the pqk/qpl entanglement search to these values, a "
                           "subset of the space's own (aer_mps already drops 'full'), e.g. "
                           "'linear,pairwise' to drop 'circular' on a wide MPS run, where "
                           "its wrap-around gate dominated the cost at 48 qubits. Must keep "
                           "'pairwise' (the default, trial 0). Omitted: unchanged")
    fold.add_argument("--input-range", default=None, metavar="LO,HI",
                      help="rescale the pqk/qpl inputs to [LO, HI] on each stage's training "
                           "rows before bandwidth (written to pqk_args/qpl_args "
                           "input_range), e.g. '0,1' so embedded PCA/UMAP coordinates "
                           "match the [0, 1] scale the bandwidth grid assumes. Not for "
                           "--quantum-space heisenberg (fixed at +-pi/2). Omitted: unchanged")
    fold.add_argument("--embeddings", default=None, metavar="E1,E2",
                      help="for datasets that are embedded, run only these of pca,umap "
                           "(default both), e.g. 'pca' for a run whose plan leaves UMAP "
                           "out. A dataset run at its raw width ('none') is unaffected. "
                           "Omitted: unchanged")
    fold.add_argument("--splits", default=None,
                      help="global iterations: '1-5' (repeat 0), '1,6,11', 'all' "
                           "(default all)")
    fold.add_argument("--qnn-readout", choices=QNN_READOUTS, default=None,
                      help="qnn's observable; 'tune' searches [global, local] (default tune)")
    args = ap.parse_args()

    manifest_only = ("split_dir", "datasets_root", "run_id", "n_trials", "wall", "datasets",
                     "datasets_file", "models", "splits", "qnn_readout", "splits_per_job",
                     "n_features", "measurement", "qpl_heads", "min_features",
                     "projection_backend", "qpl_head_args", "entanglement", "embeddings",
                     "input_range")
    if args.split_mode == "manifest":
        # The reverse of the refusal below: internal-mode knobs mean nothing here, and a
        # silently ignored --n-trials-quantum or --budget-hours would be a wrong run.
        ignored = [flag for flag, f, default in (
            ("--iter", "n_iter", ITER_DEFAULT), ("--test-size", "test_size", TEST_SIZE_DEFAULT),
            ("--n-trials-quantum", "n_trials_quantum", N_TRIALS_QUANTUM_DEFAULT),
            ("--budget-hours", "budget_hours", None), ("--price-grid", "price_grid", False),
            ("--config-dir", "config_dir", CONFIG_DIR), ("--layout", "layout", "combined"),
            ("--self-contained", "self_contained", False)) if getattr(args, f) != default]
        if ignored:
            ap.error(f"{', '.join(ignored)} do not apply with --split-mode manifest (use "
                     "--n-trials, --splits and --wall)")
        for flag, default in (("n_trials", N_TRIALS_DEFAULT), ("wall", WALL_DEFAULT),
                              ("splits", "all"), ("qnn_readout", "tune"),
                              ("splits_per_job", "1")):
            if getattr(args, flag) is None:
                setattr(args, flag, default)
        main_manifest(ap, args)
        return
    given = [f"--{f.replace('_', '-')}" for f in manifest_only if getattr(args, f) is not None]
    # Defaulted, so not in manifest_only (whose test is `is not None`); refused here by
    # value, since internal mode has no projection-arm rewrite to apply it to.
    if args.quantum_space != "default":
        given.append("--quantum-space")
    if args.n_components != N_COMPONENTS:
        given.append("--n-components")
    if given:
        ap.error(f"{', '.join(given)} only apply with --split-mode manifest")
    if args.runs_dir is None:
        args.runs_dir = RUNS_DIR
    if args.embedding_cache is None:
        args.embedding_cache = EMBEDDING_CACHE_DIR
    # Absolute, because qprofiler requires it: each job runs from its own output directory.
    args.embedding_cache = os.path.abspath(args.embedding_cache) if args.embedding_cache else None

    if not 0.0 < args.test_size < 1.0:
        ap.error(f"--test-size must lie in (0, 1), got {args.test_size}")
    if args.n_trials_quantum < 2:
        # One trial is not a search: optuna would fit once, and that single sample would
        # be reported as "tuned" against a classical arm that got n_trials=50. Refusing
        # here keeps the comparison from being quietly unfair.
        ap.error(
            f"--n-trials-quantum must be at least 2 to be a search at all, got "
            f"{args.n_trials_quantum}. To run the quantum arm untuned, set "
            f"tune_quantum: False in the template instead."
        )
    if args.budget_hours is not None and args.budget_hours <= 0:
        ap.error(f"--budget-hours must be positive, got {args.budget_hours}")
    if args.n_iter < 2:
        # n-1 degrees of freedom: one resample gives no scatter to estimate s from, and
        # the t-test is undefined. Fail here rather than after a 20-hour run.
        ap.error(f"--iter must be at least 2 for a resampled t-test, got {args.n_iter}")

    split = args.layout == "split"
    out_dir = args.runs_dir if split else args.config_dir
    if split:
        # Only the YAMLs at the top of each dataset directory are ours to replace. The
        # results/, kernels/, quantum_tuned_params/ and lsf_logs/ beside them are run
        # output and are never touched here.
        for _, csv, _, _, _ in DATASETS:
            ds_dir = os.path.join(args.runs_dir, csv[:-4])
            os.makedirs(ds_dir, exist_ok=True)
            for stale in sorted(os.listdir(ds_dir)):
                if stale.endswith((".yaml", ".yml")):
                    os.remove(os.path.join(ds_dir, stale))
    else:
        os.makedirs(args.config_dir, exist_ok=True)
        for stale in sorted(os.listdir(args.config_dir)):
            if stale.endswith((".yaml", ".yml")):
                os.remove(os.path.join(args.config_dir, stale))
    cm = _load_cost_model() if args.budget_hours is not None else None
    # The manifest's per-job hours are priced whether or not --budget-hours chose the
    # trials: submit_runs.sh orders jobs by them and status.py compares elapsed against them.
    cm_price = cm if cm is not None else (_load_cost_model() if split else None)
    manifest = []
    head = (f"iter={args.n_iter}  test_size={args.test_size:g}  ")
    if cm is None:
        print(head + f"n_trials_quantum={args.n_trials_quantum}  ->  {out_dir}")
    else:
        print(head + f"budget={args.budget_hours:g} h/job  ->  {out_dir}")
    # pred h is what the budget is checked against; exp h prices the whole search grid at its
    # mean; bound h is the same job with its frozen winner at the grid's costliest point.
    print(f"{'config':40s} {'backend':22s} {'qubits':>6s} {'embed':>12s} "
          f"{'rows':>5s} {'trials':>6s} {'pred h':>7s} {'exp h':>6s} {'bound h':>7s} {'arm':>5s}")
    walls, overruns = [], []
    for i, (folder, csv, rows, feats, why) in enumerate(DATASETS, start=1):
        backend, qubits, emb = backend_for(feats)
        ntq, pred, exp_h, bound, arm = args.n_trials_quantum, None, None, None, ""
        if cm is not None:
            bk = "mps" if backend == "mps_simulator" else "sv"
            # backend_for returns the embedding list as the literal YAML text; 'pca' in
            # it means the pca/umap pair, which qprofiler runs sequentially.
            n_emb = 2 if "pca" in emb else 1
            grid = "mean" if args.price_grid else None
            ntq = cm.choose_trials(bk, qubits, n_emb, rows, args.n_iter,
                                   args.budget_hours, test_size=args.test_size, grid=grid)
            pred, exp_h, bound = (cm.wall_hours(bk, qubits, n_emb, rows, ntq, args.n_iter,
                                                test_size=args.test_size, grid=g)
                                  for g in (grid, "mean", "bound"))
            arm = cm.slowest_arm(bk, qubits, rows, ntq, args.n_iter,
                                 test_size=args.test_size)
            walls.append((exp_h, csv[:-4], ntq, bound))
            if pred > args.budget_hours:
                overruns.append((csv[:-4], pred, ntq))
        if split:
            bk = "mps" if backend == "mps_simulator" else "sv"
            quantum = ast.literal_eval(QUANTUM_MODELS)
            same = dict(n_iter=args.n_iter, test_size=args.test_size, n_trials_quantum=ntq,
                        runs_dir=args.runs_dir, embedding_cache=args.embedding_cache)
            if not args.self_contained:
                _, pbody = build(i, folder, csv, rows, feats, why, protocol=True, **same)
                with open(os.path.join(args.runs_dir, csv[:-4], f"{PROTOCOL}.yaml"), "w") as fh:
                    fh.write(pbody)
            for e, m in split_jobs(feats):
                if args.self_contained:
                    jname, jbody = build(i, folder, csv, rows, feats, why, emb=e, model=m,
                                         **same)
                else:
                    jname, jbody = build_job(i, folder, csv, feats, e, m,
                                             runs_dir=args.runs_dir)
                path = os.path.abspath(os.path.join(args.runs_dir, csv[:-4], f"{jname}.yaml"))
                with open(path, "w") as fh:
                    fh.write(jbody)
                # Only the quantum arms are priced: the cost model is calibrated for them,
                # and the classical arms are minutes against their hours.
                jexp = jbound = None
                if cm_price is not None and m in quantum:
                    jexp, jbound = (cm_price.arm_hours(m, bk, qubits, rows, ntq, args.n_iter,
                                                       test_size=args.test_size, grid=g)
                                    for g in ("mean", "bound"))
                manifest.append((jname, csv[:-4], e, m,
                                 "quantum" if m in quantum else "classical", backend,
                                 qubits, rows, ntq, args.n_iter, jexp, jbound, path))
            name = f"{csv[:-4]}/ ({len(split_jobs(feats))} jobs)"
        else:
            name, body = build(i, folder, csv, rows, feats, why,
                               n_iter=args.n_iter, test_size=args.test_size,
                               n_trials_quantum=ntq, embedding_cache=args.embedding_cache)
            with open(os.path.join(args.config_dir, f"{name}.yaml"), "w") as fh:
                fh.write(body)
            name += ".yaml"
        print(f"{name:40s} {backend:22s} {qubits:6d} {emb:>12s} "
              f"{rows:5d} {ntq:6d} {('%.2f' % pred) if pred else '':>7s} "
              f"{('%.2f' % exp_h) if exp_h else '':>6s} {('%.2f' % bound) if bound else '':>7s} "
              f"{arm:>5s}")
    if split:
        mpath = os.path.join(args.runs_dir, "MANIFEST.tsv")
        with open(mpath, "w") as fh:
            fh.write("config\tdataset\tembedding\tmodel\tarm\tbackend\tqubits\trows\t"
                     "n_trials_quantum\titer\texp_h\tbound_h\tyaml\n")
            for row in manifest:
                fh.write("\t".join("" if v is None else (f"{v:.3f}" if isinstance(v, float)
                                                          else str(v)) for v in row) + "\n")
        print(f"\n{len(manifest)} configs written under {args.runs_dir} "
              f"({len(DATASETS)} dataset directories"
              + ("" if args.self_contained else f", each with its {PROTOCOL}.yaml")
              + f"); manifest: {mpath}")
        priced = [r for r in manifest if r[10] is not None]
        if priced:
            # One arm on one embedding is now a whole job, so the pilot's wall clock is the
            # slowest single arm, and the LSF wall is sized on that arm's frozen-winner bound.
            slow = sorted(priced, key=lambda r: r[10], reverse=True)[:5]
            print("slowest jobs (expected h / bound h): "
                  + ", ".join(f"{r[0]} {r[10]:.2f}/{r[11]:.2f}" for r in slow))
            worst = max(priced, key=lambda r: r[11])
            print(f"suggested LSF wall: {math.ceil(worst[11])}:00 (frozen-winner bound of "
                  f"{worst[0]})")
        return
    print(f"\n{len(DATASETS)} configs written to {args.config_dir}")
    if walls:
        walls.sort(reverse=True)
        print(f"slowest job (expected): {walls[0][1]} at {walls[0][0]:.2f} h "
              f"(n_trials_quantum={walls[0][2]}); 2nd {walls[1][1]} {walls[1][0]:.2f} h")
        # The wall is a kill ceiling, not a reservation, so it is sized on the tail, not on
        # the mean -- and the tail is the frozen winner. Every resample reuses whatever the
        # search picked, so a job whose search lands on ZZ/P + full + max reps pays ~3x the
        # priced fit on every full fit; a flat 1.3x on the mean used to suggest 15:00 here,
        # which a pass-by-pass simulation of this pilot kills a job at 26-41% of the time.
        # A kill is not total loss: qprofiler appends ModelResults.csv after every
        # (iteration, embedding) pass (qprofiler.py:774), so only unfinished passes are lost.
        worst = max(walls, key=lambda w: w[3])
        print(f"suggested LSF wall: {math.ceil(worst[3])}:00 (the frozen-winner bound of "
              f"{worst[1]}: search at the grid mean, every full fit at its costliest point)")
        if not args.price_grid:
            over = [f"{w[1]} {w[0]:.2f} h" for w in walls if w[0] > args.budget_hours]
            if over:
                print("expected over budget once the whole grid is priced: "
                      + ", ".join(over) + "  (--price-grid budgets against that instead)")
    for csv, pred, ntq in overruns:
        # Says so rather than quietly handing back a budget that cannot be met.
        print(f"  WARNING {csv} needs {pred:.2f} h even at the ladder minimum "
              f"n_trials_quantum={ntq}, over the {args.budget_hours:g} h budget")


if __name__ == "__main__":
    main()
