(bench-molnet)=

# Adding MoleculeNet (RDKit) datasets

A molecular corpus is the third source the benchmark can take, beside the tabular
datasets (`curate.py`) and the TCGA cohorts (`curate_tcga.py`). It enters at step 1 and
rejoins the standard pipeline at step 3, so **nothing downstream changes**: the same
`make_splits.py`, the same embedding cache, the same `submit_array.sh`.

```text
download notebook  ->  raw/moleculenet/<task>.csv   SMILES + a binary label
curate_molnet.py   ->  datasets_molnet/<id>/        <id>.csv, meta.yaml, scaffolds.csv
make_splits.py     ->  splits_molnet/v2/<id>.json   step 3, unchanged
generate_pilot_configs.py -> runs_cv/molnet1/       step 5, unchanged
```

```{admonition} Why featurisation is a script, not the notebook
:class: important
The ECFP radius, the bit count, how many dead bits were dropped, the duplicate policy and
the subsample seed are all choices a result depends on. `meta.yaml` records every one of
them, and the CSV's `sha256` is pinned into each split manifest. A notebook that
featurises in place records none of it, and the corpus could not be regenerated.
```

```{tip}
Running the whole thing on a cluster? Read {ref}`the runbook at the end <molnet-runbook>`
first — it is the same steps in order, with the cluster-specific parts (the interpreter,
`OMP_NUM_THREADS`, outbound network, `umask`) that each step below assumes.
```

## 0 · Install RDKit

```bash
conda install -c conda-forge rdkit        # or: pip install rdkit
```

RDKit is **not** a QBioCode dependency and there is no `[molnet]` extra, deliberately:
`benchmark/curate_molnet.py` is a source-checkout tool and the installed package never
imports RDKit. Install it into the environment the benchmark runs in.

DeepChem is **not** needed either. The download fetches the raw CSVs directly, which
avoids pulling in TensorFlow and — more importantly — keeps the raw SMILES rather than a
pre-featurised `DiskDataset`.

(molnet-download)=

## 1 · Download the raw tables

Run {doc}`tutorials/Artificial_data_generation/download_moleculenet_for_qprofiler`, with
`MOLNET_RAW` pointing at a **new directory holding nothing else**:

```bash
export MOLNET_RAW=$BENCH/data/raw/moleculenet
```

On a headless node, the notebook's downloads are six `curl` calls; {ref}`the runbook
<molnet-runbook>` gives them directly, with what to do when the cluster has no outbound
network.

It writes one `<task>.csv` per table plus `download_manifest.csv` with each file's
sha256. **Keep that manifest.** MoleculeNet is not versioned upstream, so the hash is the
only record of which revision a corpus was built from; without it, a silent upstream edit
is indistinguishable from a curation change.

Its section 4 lists every candidate label column with its class balance and
**missing-value count**. Read it before curating: Tox21 and SIDER leave most assays
unmeasured for most molecules, so a 7,831-row table can yield an endpoint with 6,000
measured rows, and some endpoints fall below the minority floor entirely.

## 2 · Curate

```bash
python benchmark/curate_molnet.py \
    --source-root $BENCH/data/raw/moleculenet \
    --out-root $BENCH/data/datasets_molnet \
    --tasks bace,bbbp --featurizer ecfp,desc
```

A **multi-task** table needs one call per endpoint. `--label` names the column and
`--task-name` keeps the ids distinct — without it the second call overwrites the first:

```bash
python benchmark/curate_molnet.py \
    --source-root $BENCH/data/raw/moleculenet --out-root $BENCH/data/datasets_molnet \
    --tasks clintox --label FDA_APPROVED --task-name clintox_fda --featurizer ecfp,desc
```

| Flag | Meaning |
|---|---|
| `--featurizer` | `ecfp` (Morgan bits), `count` (Morgan counts), `desc` (~210 RDKit descriptors), or a comma list |
| `--fp-bits` / `--fp-radius` | fingerprint width and radius; 1024 at radius 2 is ECFP4, the MoleculeNet convention |
| `--max-samples 2000` | stratified, seeded subsample above this; `0` keeps native size |
| `--min-minority 5` | skip an endpoint below this, since `make_splits.py` needs `k <= minority` |
| `--on-duplicate-smiles` | `drop-conflicts` (default) or `fail` |
| `--no-scaffold` | skip the Bemis–Murcko sidecar |

**Writes:** `datasets_molnet/molnet__<task>_<feat>/` with `<id>.csv` (features, then an
integer `label`), `meta.yaml` and `scaffolds.csv`, plus `inventory_molnet.csv` beside the
root. The layout is exactly `curate.py`'s, so step 3 needs no new flags.

### What it does to the molecules

Each of these is reported per task and recorded in `meta.yaml`, never silent:

- **Unparseable SMILES are dropped.** A featuriser that returns a zero vector for a bad
  string is worse than a dropped row — it becomes a plausible-looking sample at the origin.
- **Duplicate molecules are collapsed.** MoleculeNet writes the same molecule several
  ways; `CCO` and `OCC` are one molecule. Rows sharing a canonical SMILES collapse to one,
  and a molecule whose rows **disagree** on the label is dropped entirely, since no label
  for it is defensible. Left in, a duplicate pair straddling a fold boundary is a direct
  train/test leak that no amount of correct splitting detects.
- **Dead and non-finite columns are dropped.** On 1,500 molecules most of 1,024 ECFP bits
  are never set, and a constant column spends a PCA component or a qubit on nothing. A
  non-finite **column** is dropped whole rather than the rows that hit it, so the molecule
  set does not depend on which descriptors were requested.
- **Disconnected records are desalted** (`--on-disconnected`, default
  `largest-fragment`). A salt, hydrate or mixture — `[C-]#N.[Cu+]`,
  `O.O.O.O.O.O.…[Mg+2]` — keeps its largest fragment by heavy-atom count. This is
  standard QSAR desalting and a **no-op for every connected molecule**, so it touches only
  the disconnected share (BACE 0%, ClinTox 0.9%, Tox21 3.1%, BBBP 5.1%, SIDER 12.8%).
  It runs *before* canonicalisation, so a drug and its hydrochloride collapse to one
  molecule in the duplicate check — which is what they are for property prediction, and
  which removes another way for near-identical rows to straddle a fold.

  It is the default because Kier's shape indices divide by a path count that is **zero
  across disconnected fragments**: Tox21's three-atom `[C-]#N.[Cu+]` scores Φ 90,564 and
  κ₂ 22,783 against a corpus 99th percentile of 22.8, and 0.4 once desalted. `keep`
  reproduces MoleculeNet byte-for-byte including those degeneracies; `drop` removes such
  records entirely, which costs SIDER 12.8% of its molecules to fix a problem BBBP does
  not have.
- **`Ipc` and `Kappa3` are dropped from the descriptor block; `AvgIpc`, `Kappa1` and
  `Kappa2` are kept.** `Ipc` is a product over the characteristic polynomial's
  coefficients, so it grows exponentially with molecule size: on BACE it reaches
  **1.59e20** while the next-largest descriptor reaches 3.6e3.
  A single column at that scale dominates the covariance matrix PCA diagonalises and the
  distances UMAP builds, and `scaling: standard` does not rescue it — the standard
  deviation is set by the same outliers, so the column collapses to ~0 for almost every
  molecule. `AvgIpc` is the per-atom form of the same quantity and is retained, so this
  removes an unusable parameterisation rather than any information.

  `Kappa3` is **undefined, not merely extreme**: it divides by the count of 3-bond paths,
  which is zero for any compact molecule whose longest path is under three bonds —
  tert-butylamine, tetramethylammonium, methanesulfonic acid. RDKit returns a huge finite
  number rather than NaN, so the non-finite filter cannot catch it. On Tox21 that is
  **135 of 7,823 molecules (1.7%)**, topping out at 17,602 against a p99 of 22.2. These
  are ordinary correctly-parsed compounds, so unlike the salt degeneracy no amount of data
  cleaning removes them — the descriptor simply has no value for them. `Kappa1` and
  `Kappa2` are retained: they share the failure mode in principle but are defined wherever
  a molecule has one or two bonds, which every parsed molecule does.

- **Heavy-tailed columns are reported, never altered.** A column whose maximum exceeds
  its own 99th percentile by 100× is listed in `heavy_tailed_columns` and printed at
  curation time. ClinTox's `Kappa3` is the live example: median 3.6, p99 29, **max
  185,141 on one molecule**. Unlike `Ipc` this is a legitimate descriptor with one
  extreme structure, so dropping the column would cost the other 1,441 molecules a usable
  feature — and dropping the *molecule* would make the `desc` and `ecfp` encodings of one
  task cover different molecules, which is exactly what the single-cluster argument
  assumes they do not. Clipping is a modelling decision, not a curation one, so the
  curator reports and leaves it to you.

```{tip}
`meta.yaml` records `max_abs_feature`, `widest_feature_column` and `heavy_tailed_columns`,
and `inventory_molnet.csv` carries `max_abs_feature` per dataset. Read them before
trusting a `desc` run: a scale problem is far easier to catch here than from a flat
accuracy curve later.
```
- **Large tables are subsampled**, stratified and seeded, with the original *n* in
  `meta.yaml`. HIV (~41k) and Tox21 (~7.8k) cannot run on arms that are quadratic in rows.

```{warning}
**These are random folds, not scaffold folds.** `group_col` is `None`, and the scaffolds
go to `scaffolds.csv` rather than into the dataset CSV — because `make_splits.py` reads
`group_col` as a *column of the CSV*, and QProfiler takes every column but the last as a
feature (`X = rawdata.iloc[:, :-1]`). A scaffold string there would be handed to the
models as a near-unique identifier: a worse leak than the one it fixes.

Random splits on fingerprints are **optimistic**, because close analogues land on both
sides. Scaffold-grouped folds need a QProfiler change (a non-feature group column), and
the sidecar is what that change would read. Until then, say "random split" when reporting
these numbers.
```

## 3 · Freeze the splits

No new code — `make_splits.py` reads the output as-is:

```bash
python benchmark/make_splits.py \
    --datasets $BENCH/data/datasets_molnet \
    --out $BENCH/data/splits_molnet/v2
```

Check the `min val minority` column it prints. Fingerprint tasks are often imbalanced,
and a validation side with fewer than 3 minority rows moves balanced accuracy in steps of
1/(2·minority) or coarser, which makes validation-based arm selection noisy. Such
datasets are listed and kept, not dropped.

## 4 · Hold-out and clustering (optional)

```{note}
**Skip this step if you are running QProfiler rather than the meta-analysis.** It writes
only `holdout.csv`, which step 11 reads. It does not touch the datasets, filter them, or
affect their labels — curate → split → configure → run works without it.

A **cluster** here is a group of *datasets* treated as one unit of evidence, so correlated
datasets are not counted as independent findings. It has nothing to do with the number of
**label classes**: every curated dataset is binary, which `curate_molnet.py` enforces and
`make_splits.py` re-checks on every fold side.
```

Every `meta.yaml` carries `family: molnet`, which both `holdout.SINGLE_CLUSTER_FAMILY_PREFIXES`
and `meta_regression.SINGLE_CLUSTER_SOURCES` treat as **one cluster**. That is deliberate
and conservative: the tasks share a molecule universe and a featurisation pipeline, and
`molnet__bace_ecfp1024` and `molnet__bace_desc` are the same molecules twice. Counting
twenty endpoints as twenty independent units would inflate the evidence more than any
other block in the corpus.

```{important}
**Draw the hold-out over the combined corpus, not over `datasets_molnet` alone.** Because
every MoleculeNet dataset is one cluster, `holdout.py` pointed at that directory by itself
fails outright:

    ValueError: 1 clusters at fraction 0.3 leave an empty side

Read "clusters" there as *groups of datasets*, not label classes — the message is saying
there is only one group to draw from, not that a dataset lacks a second class.

That is the clustering working, not a bug. The hold-out is a property of the whole corpus,
so point it at a directory holding all the sources (or pass a `--cluster-map` covering
them), and let MoleculeNet be one cluster among many:

```bash
python benchmark/holdout.py --datasets $BENCH/data/datasets_all \
    --fraction 0.2 --seed <recorded seed> --out $BENCH/holdout.csv
```

If MoleculeNet is the only source you are adding, the corpus needs more *independent*
sources before a meta-analysis hold-out means anything — not a finer split of this one.
```

(molnet-embeddings)=

## 5 · Configure, and the embeddings

```bash
cd $REPO/experiments/pilot10
python generate_pilot_configs.py --split-mode manifest \
    --datasets-root $BENCH/data/datasets_molnet \
    --split-dir $BENCH/data/splits_molnet/v2 \
    --runs-dir $BENCH/runs_cv --run-id molnet1 \
    --datasets all --splits all --n-trials 30 \
    --splits-per-job 'classical=all,qsvc=all,pqk=5' \
    --embed-above 13 --wall auto
```

**Every MoleculeNet dataset is embedded.** ECFP at 1,024 bits and descriptors at ~210 are
both far above `--embed-above 13`, so each gets `['pca', 'umap']` to `--n-components 8`
and the quantum arms run on the exact simulator at 8 qubits. Two consequences worth
knowing before you submit:

- There is **no `['none']` pass** here, unlike the narrow tabular datasets. The quantum
  arms never see a raw fingerprint; they see its 8-component projection.
- PCA on a sparse binary matrix is dominated by bit frequency. If you want the raw-width
  arms too, add a run with `--embed-above 2048` and `--models pqk` only — `qsvc` on MPS
  is quadratic in rows and will not finish at that width.

Then write the cache **once**, before anyone submits:

```bash
UMASK=002 PRECOMPUTE_ONLY=1 RUNS=$BENCH/runs_cv/molnet1 ./submit_runs.sh
```

Wait for `N written, 0 problems`. Do not skip this and do not set `CACHE_CHECK=0`: a job
whose cache is missing raises `EmbeddingCacheError` before fitting anything, and on the
first `full1` sweep that cost 156 failed jobs, none distinguishable from a real failure
without opening a log. Because *every* dataset here is embedded, a missing cache fails the
**whole** run rather than part of it.

(molnet-sharing)=

## 6 · Divide the compute

One frozen task list, divided by range, into one results tree everybody can write to.
The full procedure — group permissions, the `umask 002` that makes a shared tree
resumable, the smoke test, and the two independent skips — is
`experiments/pilot10/SHARED_RUN.md`. **Read sections 1–4 of it before handing out ranges;
they are the part that decides whether collating works.** What follows is only the
division itself.

**Agree one number first.** The first person to run `--count` freezes `tasks.tsv`;
everyone else must see the same total *and* the same sha256:

```bash
export RUNS=$BENCH/runs_cv/molnet1
cd $REPO/experiments/pilot10
./submit_array.sh --count
./submit_array.sh --list 5000          # same number, same config, for both of you
```

A different sha256 means someone's list came from a different manifest or filters, and
their task 5000 is not yours. Compare before submitting, not after.

Then each person takes a share. `SHARE=k/n` is the k-th of n equal contiguous shares, so
nobody has to compute boundaries:

| person | command |
|---|---|
| you | `UMASK=002 SHARE=1/3 ./submit_array.sh` |
| colleague A | `UMASK=002 SHARE=2/3 ./submit_array.sh` |
| colleague B | `UMASK=002 SHARE=3/3 ./submit_array.sh` |

```{warning}
`SHARE` and an explicit range must agree across the team: three people on `SHARE=k/3`
covers everything exactly once, but `SHARE=1/3` beside a hand-typed `1 200000` does not.
And **never** pass `REBUILD=1` on a shared tree — it renumbers every task, and from that
moment two people running "their range" are running overlapping work.
```

Splitting by range rather than by dataset is what makes the run resumable: `SKIP_DONE=1`
(on by default) asks `status.py --todo` whether each element's config is already complete
and exits in under a second if so, reading *result files* rather than the scheduler. So
recovery is "everyone re-runs their own range" — finished work is absorbed, not repeated,
including work someone else finished.

Dividing by dataset instead is tempting and worse: the per-dataset cost here varies by
more than an order of magnitude (a `desc` dataset at 210 features against a `qsvc` pass on
2,000 rows), so equal dataset counts are not equal work.

## 7 · Watch, collect, analyse

```bash
./status.py --runs-dir $RUNS --no-lsf
./collate_results.py --runs-dir $RUNS --out-dir $RUNS/collated
```

Use `--no-lsf` and mean it: `bjobs` shows only your own jobs, so a config a colleague is
running right now has result rows but no visible job and is reported as `partial` or
`failed`. In a shared run, trust `done` and read everything else as "not finished here
yet"; re-judge `failed` only once every queue is drained.

From there the analysis is unchanged — {doc}`analyze`, with the one caveat from step 2
carried into the write-up: these are **random** splits of a molecular corpus, and
MoleculeNet counts as one cluster.

(molnet-runbook)=

## Appendix · The whole thing on a cluster, in order

Everything up to submission is **one person's job, done once**. Only step R7 is shared.
Substitute your own paths for `$BENCH`, `$REPO` and the group.

### R0 · Session setup, every time

```bash
source /dccstor/cgq4hls/Q/env_qbc/bin/activate     # your environment
export BENCH=/dccstor/cgq4hls/Q/bench1
export REPO=$PWD                                   # a QBioCode checkout
export PY=$(command -v python)                     # ABSOLUTE; submit_runs.sh needs it
export OMP_NUM_THREADS=1                           # login nodes kill >8-core trees
umask 002                                          # shared tree stays group-writable
cd $REPO
```

```{warning}
`submit_runs.sh` has **no default interpreter** — activate the environment or export an
absolute `PY`. Without it, jobs are submitted naming an interpreter the compute node
cannot execute and die the moment they are dispatched (`env: '...': Permission denied`).

Keep every path on `/dccstor`. **`/tmp` is local to each login node**, so a run directory
there is invisible to the compute nodes and to the login node you reattach from tomorrow.
```

### R1 · Install RDKit into that environment

```bash
pip install rdkit
python -c "import rdkit; print(rdkit.__version__)"
```

### R2 · Download the raw tables

**Check outbound network first** — many clusters have none from login nodes:

```bash
curl -sSI --max-time 20 https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/bace.csv \
  | head -1
```

A `HTTP/1.1 200` means go ahead:

```bash
export MOLNET_RAW=$BENCH/data/raw/moleculenet
mkdir -p $MOLNET_RAW && cd $MOLNET_RAW
BASE=https://deepchemdata.s3.us-west-1.amazonaws.com/datasets
curl -sSLO $BASE/bace.csv
curl -sSL -o bbbp.csv     $BASE/BBBP.csv
curl -sSL -o clintox.csv.gz $BASE/clintox.csv.gz
curl -sSL -o tox21.csv.gz   $BASE/tox21.csv.gz
curl -sSL -o sider.csv.gz   $BASE/sider.csv.gz
gunzip -f ./*.gz
sha256sum ./*.csv | tee download_manifest.txt    # KEEP THIS
cd $REPO
```

No network? Download on your laptop (the notebook does exactly the above) and copy up:

```bash
rsync -av ~/molnet_raw/ ccc-login2:$BENCH/data/raw/moleculenet/
```

**Keep `download_manifest.txt`.** MoleculeNet is not versioned upstream, so the hashes are
the only record of which revision the corpus came from.

### R3 · Curate

```bash
python benchmark/curate_molnet.py \
    --source-root $MOLNET_RAW --out-root $BENCH/data/datasets_molnet \
    --tasks bace,bbbp --featurizer ecfp,desc

python benchmark/curate_molnet.py \
    --source-root $MOLNET_RAW --out-root $BENCH/data/datasets_molnet \
    --tasks clintox --label FDA_APPROVED --task-name clintox_fda --featurizer ecfp,desc

python benchmark/curate_molnet.py \
    --source-root $MOLNET_RAW --out-root $BENCH/data/datasets_molnet \
    --tasks clintox --label CT_TOX --task-name clintox_tox --featurizer ecfp,desc
```

Tox21 and SIDER offer 12 and 27 endpoints. `--list-endpoints` prints them with their
measured rows, missing counts and minority class, and writes nothing (so `--out-root` is
not needed):

```bash
python benchmark/curate_molnet.py --source-root $MOLNET_RAW \
    --tasks tox21,sider --list-endpoints
```

Pick the `usable` ones, then curate each with `--label` and `--task-name`.

Check `$BENCH/data/inventory_molnet.csv` before continuing: `n`, `p`, `minority_n` and
`max_abs_feature` per dataset.

### R4 · Freeze the splits

```bash
python benchmark/make_splits.py \
    --datasets $BENCH/data/datasets_molnet \
    --out $BENCH/data/splits_molnet/v2
```

Must end `wrote N manifests (…) to …` with no `FAIL` lines. Record the hashes:

```bash
sha256sum $BENCH/data/splits_molnet/v2/*.json > $BENCH/data/splits_molnet/v2/SHA256SUMS
```

### R5 · Write the job YAMLs

```bash
cd $REPO/experiments/pilot10
python generate_pilot_configs.py --split-mode manifest \
    --datasets-root $BENCH/data/datasets_molnet \
    --split-dir $BENCH/data/splits_molnet/v2 \
    --runs-dir $BENCH/runs_cv --run-id molnet1 \
    --datasets all --splits all --n-trials 30 \
    --splits-per-job 'classical=all,qsvc=all,pqk=5' \
    --embed-above 13 --wall auto
export RUNS=$BENCH/runs_cv/molnet1
```

**Read the core-hours it prints before committing a cluster to it.**

### R6 · Write the embedding cache — once, and wait for it

```bash
UMASK=002 PRECOMPUTE_ONLY=1 RUNS=$RUNS ./submit_runs.sh
```

Wait for `N written, 0 problems`. This submits nothing and takes tens of minutes on a
large run (importing UMAP costs ~90 s per call, checking ~0.3 s per config), so run it in
`tmux`. Do not hand out ranges before it reports clean.

```{warning}
Every MoleculeNet dataset is embedded, so a missing cache fails the **whole** run, not
part of it. `submit_array.sh` runs `CACHE_CHECK=1` by default and refuses a range the
cache cannot serve — do not set `CACHE_CHECK=0` to get past that; it is telling you this
step has not finished.
```

### R7 · Share the compute

Make the tree group-writable first (`SHARED_RUN.md` §1), then everyone:

```bash
tmux new -s molnet          # note `hostname` -- tmux is per login node
source /dccstor/cgq4hls/Q/env_qbc/bin/activate
export BENCH=/dccstor/cgq4hls/Q/bench1 RUNS=$BENCH/runs_cv/molnet1
umask 002 && cd $REPO/experiments/pilot10

./submit_array.sh --count                  # same total AND sha256 for everyone
UMASK=002 SHARE=1/3 ./submit_array.sh      # 2/3 and 3/3 for the others
```

Detach with `Ctrl-b` `d`. Then watch, and collect when the queues drain:

```bash
watch -n 300 ./status.py --runs-dir $RUNS --no-lsf
UMASK=002 SHARE=1/3 ./submit_array.sh      # each person re-runs their range once
./collate_results.py --runs-dir $RUNS --out-dir $RUNS/collated
```

### What each step leaves behind

| Step | Writes | Done when |
|---|---|---|
| R2 | `data/raw/moleculenet/*.csv` | `download_manifest.txt` saved |
| R3 | `data/datasets_molnet/<id>/` | `inventory_molnet.csv`, no `FAIL` |
| R4 | `data/splits_molnet/v2/*.json` | `wrote N manifests`, no `FAIL` |
| R5 | `runs_cv/molnet1/`, `MANIFEST.tsv` | core-hours read and accepted |
| R6 | `runs_cv/molnet1/embeddings/` | `0 problems` |
| R7 | `runs_cv/molnet1/<id>/results/` | `status.py` all `done` |
