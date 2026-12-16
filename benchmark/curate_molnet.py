#!/usr/bin/env python3
"""Curate MoleculeNet binary classification tasks into the corpus layout, with RDKit.

    python benchmark/curate_molnet.py --source-root $BENCH/data/raw/moleculenet \\
        --out-root $BENCH/data/datasets_molnet --featurizer ecfp

    python benchmark/curate_molnet.py --source-root $BENCH/data/raw/moleculenet \\
        --out-root $BENCH/data/datasets_molnet --featurizer ecfp,desc

Writes ``<out-root>/molnet__<task>_<feat>/molnet__<task>_<feat>.csv`` plus a ``meta.yaml``
per task, in exactly the shape ``benchmark/make_splits.py`` and
``experiments/pilot10/generate_pilot_configs.py`` already consume -- features first, an
integer ``label`` in {0, 1} last, one CSV per directory, row order frozen.

Separate from ``curate.py`` for the same reason ``curate_tcga.py`` is: that script's work
is one-hot encoding, identifier-column detection and a cross-source dedup list, none of
which applies to a SMILES table. The work here is molecule parsing, canonicalisation and
featurisation, which none of the other sources need. Sharing the code would mean sharing
the conditionals rather than the behaviour.

It reads the RAW tables the download notebook fetches (``<source-root>/<task>.csv`` with a
SMILES column and a binary label column) -- never DeepChem's featurised ``DiskDataset``.
Featurisation belongs in a script that records what it did, not in a notebook: the ECFP
radius, the bit count, the dropped-bit count and the subsample seed are all choices the
benchmark has to be able to reproduce from ``meta.yaml`` alone.

What this does, and the choices it makes
----------------------------------------
* **Parses every SMILES once, with RDKit**, and drops what will not parse -- REPORTED per
  task, never silently. A featuriser that returns a zero vector for an unparseable string
  is worse than a dropped row: it becomes a valid-looking sample at the origin.
* **Canonicalises and de-duplicates.** MoleculeNet tables contain the same molecule
  written several ways. Two rows with one canonical SMILES are one molecule: if their
  labels agree, one row is kept; if they DISAGREE the molecule is dropped entirely, since
  no label for it is defensible. Both counts land in ``meta.yaml``. Left in, a duplicate
  pair straddling a fold boundary is a direct train/test leak.
* **Featurises to a named, reproducible width** (``--featurizer``):

  - ``ecfp`` -- Morgan/ECFP4 bits, ``--fp-bits`` wide at ``--fp-radius`` (default
    1024 at radius 2). The MoleculeNet convention.
  - ``count`` -- the same fingerprint as integer counts, keeping the multiplicity binary
    ECFP discards.
  - ``desc`` -- RDKit's physico-chemical descriptor block (~210 continuous features:
    MolWt, LogP, TPSA, ring and fragment counts). Dense and low-dimensional, so it is the
    variant closest in character to the existing tabular corpus.

  Each is its own ``dataset_id`` suffix, so two encodings of one task never collide, and
  they share one ``family`` so the hold-out draw cannot put one in discovery and its twin
  in the held-back set (``benchmark/holdout.py`` draws by cluster, not by dataset).
* **Drops dead columns, and counts them.** On 1,500 molecules most of 1,024 ECFP bits are
  never set; a constant column spends a PCA component or a qubit on nothing. Descriptors
  additionally produce NaN and +-inf on some molecules (``Ipc`` overflows on large
  rings) -- such a COLUMN is dropped whole rather than the rows that hit it, so the
  molecule set does not depend on which descriptors were asked for.
  Dropped AFTER any subsample, because subsampling can make a bit constant that was not.
* **Subsamples above ``--max-samples``, with the seed in ``meta.yaml``.** The quantum arms
  are at best quadratic in rows (``benchmark/README.md``, known limits), so HIV (~41k) and
  the Tox21 tasks (~8k) cannot run at native size. The draw is stratified, seeded, and
  recorded with the original n and the resulting class counts, so it is reproducible and
  visible in the inventory. ``--max-samples 0`` disables it and curates at native size.
* **Scaffolds to a SIDECAR, and ``group_col: None``.** ``scaffolds.csv`` beside the CSV
  holds the Bemis-Murcko scaffold of each row, in row order, with the scaffold counts
  summarised in ``meta.yaml``. It is NOT a column of the dataset CSV and NOT named as
  ``group_col``, because ``make_splits.py`` reads ``group_col`` as ``frame[group_col]``
  -- a column of the CSV -- and ``qbiocode/apps/qprofiler/qprofiler.py`` takes every
  column but the last as a feature (``X = rawdata.iloc[:, :-1]``). A scaffold string
  there would be handed to the models as a near-unique identifier, a worse leak than the
  one it fixes. Scaffold-grouped folds are therefore a QProfiler change, not a curation
  flag; the sidecar is what that change would read, and what lets the random-split
  optimism be QUANTIFIED meanwhile. See ``--scaffold`` and the note it prints.

Reading the output
------------------
``inventory_molnet.csv`` beside ``--out-root`` lists every curated task. Every
``meta.yaml`` carries ``family: molnet``, so the tasks form ONE cluster in
``benchmark/holdout.py`` -- 20 fingerprint datasets from one curation pipeline are not 20
independent units of evidence, and ``holdout.py`` must list ``molnet`` in
``SINGLE_CLUSTER_FAMILY_PREFIXES`` for that to take effect.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

GENERATOR_VERSION = "curate_molnet/1.0"

#: One cluster for every MoleculeNet task and every encoding of one: the molecules, the
#: curation pipeline and the featurisation are shared, so their results are correlated.
#: ``holdout.py`` resolves a cluster per dataset from this; keep it in that module's
#: SINGLE_CLUSTER_FAMILY_PREFIXES.
FAMILY = "molnet"

#: Column names that hold SMILES in the MoleculeNet raw CSVs, in search order. BACE ships
#: ``mol``, BBBP ships ``smiles``, ClinTox and Tox21 ship ``smiles``, HIV ships ``smiles``.
SMILES_COLUMNS = ("smiles", "SMILES", "mol", "Smiles", "canonical_smiles")

#: Columns that are identifiers or free text in the raw tables, never features or labels.
#: They are dropped before the label column is looked for, so ``--label`` never resolves
#: to one of them.
NON_LABEL_COLUMNS = ("mol_id", "CID", "name", "num", "Model", "Unnamed: 0")

#: The label column of each single-endpoint table, so the common case needs no ``--label``.
#: This is not a convenience shortcut only: ``bace.csv`` ships 595 columns -- 590
#: pre-computed descriptors, plus ``pIC50``, which is the CONTINUOUS FORM OF ``Class``.
#: Without this map every one of them is an equally plausible "label column", and the
#: one a careless ``--label`` is likeliest to reach is the direct leak. A multi-task
#: table (clintox, tox21, sider) is deliberately absent: there is no single right
#: endpoint for it, so it must be named explicitly.
KNOWN_LABELS = {
    "bace": "Class",
    "bbbp": "p_np",
    "BBBP": "p_np",
    "hiv": "HIV_active",
    "HIV": "HIV_active",
}

#: Columns that encode a task's own label on a finer scale. Refused as ``--label``
#: outright: ``pIC50`` thresholded is exactly BACE's ``Class``, so a model given it
#: scores near-perfectly and measures nothing.
LEAKING_COLUMNS = {"bace": ("pIC50",)}

#: Descriptors dropped from the ``desc`` block, and why. ``Ipc`` (Bonchev-Trinajstic
#: information content) is a PRODUCT over the characteristic polynomial's coefficients, so
#: it grows exponentially with molecule size: on BACE it reaches 1.59e20 while the
#: next-largest descriptor, BertzCT, reaches 3.6e3 -- seventeen orders of magnitude apart,
#: and large enough to overflow to inf on bigger molecules. One such column dominates the
#: covariance matrix that PCA diagonalises and the distances UMAP builds, and standard
#: scaling does not rescue it: the std is set by the same outliers, so the column
#: collapses to ~0 for almost every molecule. RDKit ships ``AvgIpc``, the per-atom
#: (bounded) form of exactly the same quantity, which is kept -- so dropping this loses
#: no information, it removes an unusable parameterisation of information that is
#: retained. Recorded in meta.yaml under ``dropped_pathological_columns``.
#:
#: ``Kappa3`` is undefined, not merely extreme. Kier's kappa-3 divides by the number of
#: 3-BOND PATHS, which is zero for any compact molecule whose longest path is shorter than
#: three bonds -- tert-butylamine, tetramethylammonium, methanesulfonic acid. RDKit returns
#: a huge finite number rather than NaN, so the non-finite filter does not catch it: on
#: Tox21 that is 135 of 7,823 molecules (1.7%), 31 of them above 100, topping out at 17,602
#: against a 99th percentile of 22.2. These are ordinary, connected, correctly parsed
#: compounds, so no amount of data cleaning removes them -- unlike the disconnected-salt
#: degeneracy, which --on-disconnected does fix. Kappa1, Kappa2 and the other shape indices
#: are retained; they share the failure mode in principle but are defined wherever a
#: molecule has at least one or two bonds, which every parsed molecule does.
PATHOLOGICAL_DESCRIPTORS = {
    "Ipc": "unbounded product, ~1e20 on medium molecules; AvgIpc is its bounded twin",
    "Kappa3": "divides by the 3-bond path count, which is 0 for compact molecules "
              "(1.7% of Tox21); RDKit returns a huge number, not NaN",
}

FEATURIZERS = ("ecfp", "count", "desc")

#: Suffix each featuriser contributes to the dataset_id. Kept explicit rather than derived
#: so the fingerprint width is visible in the id: a 1024-bit and a 2048-bit ECFP corpus
#: must not share one directory name.
DUPLICATE_POLICIES = ("drop-conflicts", "fail")

#: What to do with a record whose SMILES holds several disconnected fragments -- a salt,
#: a hydrate or a mixture (``[C-]#N.[Cu+]``, ``O.O.O...[Mg+2]``).
#:
#: ``largest-fragment`` (the default) keeps the largest fragment by heavy-atom count, the
#: standard QSAR desalting step. It is a NO-OP for every connected molecule, so it touches
#: only the 0-13% of records that are disconnected (BACE 0%, ClinTox 0.9%, Tox21 3.1%,
#: BBBP 5.1%, SIDER 12.8%), and it is applied BEFORE canonicalisation so that a drug and
#: its hydrochloride collapse to one molecule in the duplicate check -- which is what they
#: are, for property prediction.
#:
#: Why it is the default rather than an opt-in: RDKit's Kier shape indices divide by the
#: count of 2-bond paths, which is ZERO across disconnected fragments whose atom count
#: still exceeds two. Tox21's ``[C-]#N.[Cu+]`` -- three atoms -- therefore scores
#: Phi 90,564 against a corpus 99th percentile of 22.8, and Kappa2 22,783. That is not an
#: extreme shape, it is an undefined one, and a single such row makes Phi, Kappa2 and
#: Kappa3 useless for the other 1,999 molecules in the dataset once standard scaling has
#: divided by its standard deviation. Desalting returns Phi 0.4 for that record, and
#: changes nothing for CCO, benzene or CO2.
#:
#: ``keep`` reproduces MoleculeNet's records exactly, degeneracies included; ``drop``
#: removes disconnected records entirely, which costs SIDER 12.8% of its molecules and is
#: the bluntest of the three -- BBBP is 5.1% disconnected with no degeneracy at all, so
#: dropping is not the targeted fix it looks like. The choice is recorded in meta.yaml.
DISCONNECTED_POLICIES = ("largest-fragment", "keep", "drop")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _rdkit():
    """Import RDKit, with an actionable message when it is absent.

    Imported through a function rather than at module scope so ``--help`` and the tests'
    argument checks work in an environment without RDKit.
    """
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as error:  # pragma: no cover - environment, not logic
        raise SystemExit(
            "curate_molnet.py needs RDKit: conda install -c conda-forge rdkit\n"
            f"  ({error})"
        ) from error
    # RDKit logs one WARNING per unparseable or sanitisation-fixed molecule to stderr.
    # The counts are reported per task below, which is the form worth reading; the
    # per-molecule stream buries it.
    RDLogger.DisableLog("rdApp.*")
    return Chem, Descriptors, MurckoScaffold


def _morgan_generator(radius: int, bits: int):
    """A Morgan fingerprint generator, across RDKit's API change.

    ``AllChem.GetMorganFingerprintAsBitVect`` is deprecated in favour of
    ``rdFingerprintGenerator`` and warns on every call in recent RDKit; the old name is
    still the only one in older builds. Resolve once, here, rather than per molecule.
    """
    try:
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError:  # pragma: no cover - older RDKit
        from rdkit.Chem import AllChem

        def as_bits(mol):
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=bits)
            return np.frombuffer(bytes(fp.ToBitString(), "ascii"), dtype="u1") - ord("0")

        def as_counts(mol):
            fp = AllChem.GetHashedMorganFingerprint(mol, radius=radius, nBits=bits)
            out = np.zeros(bits, dtype=np.int64)
            for index, value in fp.GetNonzeroElements().items():
                out[index] = value
            return out

        return as_bits, as_counts

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    return generator.GetFingerprintAsNumPy, generator.GetCountFingerprintAsNumPy


def describe_endpoints(path: Path, min_minority: int) -> pd.DataFrame:
    """One row per candidate label column of ``path``, with how usable each one is.

    The headless equivalent of the download notebook's survey section: on a cluster the
    notebook is not available, and Tox21 and SIDER offer 12 and 27 endpoints whose
    measured counts differ by thousands of rows. ``--label`` has to name one of these, so
    there has to be a way to read the list without curating anything.

    Counts are of the RAW table, so they are upper bounds: curation additionally drops
    unparseable SMILES and collapses duplicate molecules.

    Args:
        path: A raw ``<task>.csv``.
        min_minority: The floor a usable endpoint's minority class must clear.

    Returns:
        Columns ``task, label_col, n_measured, n_missing, n_classes, minority, usable``,
        the binary ones first and then by measured rows.
    """
    table = pd.read_csv(path)
    smiles_col = next((c for c in SMILES_COLUMNS if c in table.columns), None)
    leaking = LEAKING_COLUMNS.get(path.stem, ())
    rows = []
    for column in table.columns:
        if column == smiles_col or column in NON_LABEL_COLUMNS:
            continue
        values = table[column].dropna()
        counts = values.value_counts()
        minority = int(counts.min()) if len(counts) == 2 else None
        rows.append({
            "task": path.stem,
            "label_col": column,
            "n_measured": int(len(values)),
            "n_missing": int(table[column].isna().sum()),
            "n_classes": int(values.nunique()),
            "minority": minority,
            "usable": bool(len(counts) == 2 and minority >= min_minority
                           and column not in leaking),
            "note": "LEAKS THE LABEL" if column in leaking else "",
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(["usable", "n_measured"], ascending=[False, False])


def read_raw(path: Path, label: str | None) -> tuple[pd.Series, pd.Series, str, str]:
    """The (smiles, label) columns of one raw MoleculeNet CSV.

    Args:
        path: ``<source-root>/<task>.csv``.
        label: The label column to use, or None to resolve it from KNOWN_LABELS or from
            a table that has exactly one candidate.

    Returns:
        (smiles series, label series, smiles column name, label column name).

    Raises:
        ValueError: When no SMILES column is found, or the label column is absent,
            ambiguous, or a known leak of the task's own label.
    """
    table = pd.read_csv(path)
    smiles_col = next((c for c in SMILES_COLUMNS if c in table.columns), None)
    if smiles_col is None:
        raise ValueError(
            f"no SMILES column in {path.name}: looked for {list(SMILES_COLUMNS)}, "
            f"found {list(table.columns)[:8]}"
        )

    leaking = LEAKING_COLUMNS.get(path.stem, ())
    candidates = [c for c in table.columns
                  if c != smiles_col and c not in NON_LABEL_COLUMNS and c not in leaking]
    known = KNOWN_LABELS.get(path.stem)

    if label is not None:
        if label in leaking:
            raise ValueError(
                f"--label {label!r} encodes {path.stem}'s own label on a finer scale "
                f"(thresholded, it IS the label); use --label {known!r}"
            )
        if label not in table.columns:
            raise ValueError(
                f"--label {label!r} is not a column of {path.name}; "
                f"candidates: {candidates[:12]}"
            )
        label_col = label
    elif known is not None and known in table.columns:
        # A single-endpoint table whose label column is known. bace.csv additionally
        # ships 590 descriptor columns, so "the one remaining candidate" never resolves
        # there, and the table is not ambiguous in any real sense.
        label_col = known
    elif len(candidates) == 1:
        label_col = candidates[0]
    else:
        # Multi-task tables (Tox21, SIDER, ClinTox) need the task named. Guessing one
        # would silently benchmark a different endpoint than the id claims.
        binary = [c for c in candidates if table[c].dropna().nunique() == 2]
        raise ValueError(
            f"{path.name} holds {len(candidates)} candidate label columns; name one with "
            f"--label (and --task-name). Binary ones: {binary[:12]}"
            + (f" (+{len(binary) - 12} more)" if len(binary) > 12 else "")
        )
    return table[smiles_col], table[label_col], smiles_col, label_col


def parse_molecules(smiles: pd.Series, labels: pd.Series,
                    on_duplicate: str = "drop-conflicts",
                    on_disconnected: str = "largest-fragment",
                    ) -> tuple[list, pd.Series, dict]:
    """Parse, desalt, canonicalise and de-duplicate one task's molecules.

    Args:
        smiles: Raw SMILES strings.
        labels: The matching binary labels (may hold NaN for unmeasured molecules).
        on_duplicate: ``drop-conflicts`` keeps one row per canonical SMILES and drops a
            molecule whose duplicate rows disagree on the label; ``fail`` refuses any
            duplicate.
        on_disconnected: One of DISCONNECTED_POLICIES; see that constant for why
            ``largest-fragment`` is the default.

    Returns:
        (RDKit mols in kept order, their labels as 0/1 ints, a report dict).

    Raises:
        ValueError: On ``fail`` with duplicates present, a non-binary label, or no rows
            surviving.
    """
    Chem, _, _ = _rdkit()

    frame = pd.DataFrame({"smiles": smiles.to_numpy(), "label": labels.to_numpy()})
    rows_in = len(frame)

    # Unmeasured labels first: a molecule with no label cannot contribute to a binary
    # task, and dropping it before parsing saves parsing it.
    frame = frame[frame["label"].notna()]
    missing_label = rows_in - len(frame)
    frame = frame[frame["smiles"].notna() & (frame["smiles"].astype(str).str.strip() != "")]
    missing_smiles = rows_in - missing_label - len(frame)

    mols, canonical, keep = [], [], []
    disconnected = desalted = dropped_disconnected = 0
    for position, smi in enumerate(frame["smiles"].astype(str)):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        # Desalting happens HERE -- before canonicalisation, so a drug and its
        # hydrochloride reduce to the same canonical SMILES and the duplicate check
        # below collapses them; and before featurisation, so every encoding of this task
        # sees the same molecules (which is what the single-cluster argument assumes).
        # sanitizeFrags must stay TRUE. A fragment returned unsanitised carries no
        # initialised RingInfo, and the Morgan generator queries it, so the ecfp
        # featuriser dies with "RingInfo not initialized" on the first ring-containing
        # salt -- while desc, which does not query it, succeeds. That asymmetry made the
        # bug look dataset-specific: BACE has no disconnected records at all, so its ecfp
        # pass was fine while every other task's failed.
        try:
            fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        except Exception:  # noqa: BLE001 - a fragment that will not sanitise on its own
            fragments = (mol,)
        if len(fragments) > 1:
            disconnected += 1
            if on_disconnected == "drop":
                dropped_disconnected += 1
                continue
            if on_disconnected == "largest-fragment":
                mol = max(fragments, key=lambda f: (f.GetNumHeavyAtoms(), f.GetNumAtoms()))
                desalted += 1
        mols.append(mol)
        canonical.append(Chem.MolToSmiles(mol))
        keep.append(position)
    unparseable = len(frame) - len(keep) - dropped_disconnected
    if not keep:
        raise ValueError("no molecule parses")

    frame = frame.iloc[keep].reset_index(drop=True)
    frame["canonical"] = canonical
    frame["_mol_position"] = np.arange(len(frame))

    classes = sorted(pd.unique(frame["label"]))
    if len(classes) != 2:
        raise ValueError(
            f"{len(classes)} label values {classes[:5]}; QProfiler requires binary labels "
            "(model_evaluation.roc_auc_score is binary-only)"
        )
    mapping = {classes[0]: 0, classes[1]: 1}
    frame["label"] = frame["label"].map(mapping).astype(int)

    # One canonical SMILES is one molecule, however many rows wrote it. Rows that agree
    # collapse to one; rows that disagree make the molecule unlabelable, so it goes.
    per_molecule = frame.groupby("canonical")["label"].agg(["nunique", "size"])
    conflicted = set(per_molecule.index[per_molecule["nunique"] > 1])
    duplicated_rows = int((per_molecule["size"] - 1).clip(lower=0).sum())
    if on_duplicate == "fail" and duplicated_rows:
        raise ValueError(
            f"{duplicated_rows} duplicate row(s) over "
            f"{int((per_molecule['size'] > 1).sum())} canonical SMILES; "
            "pass --on-duplicate-smiles drop-conflicts to collapse them"
        )
    frame = frame[~frame["canonical"].isin(conflicted)]
    frame = frame.drop_duplicates(subset="canonical", keep="first")
    if frame.empty:
        raise ValueError("no molecule survives de-duplication")

    report = {
        "rows_in": int(rows_in),
        "rows_missing_label": int(missing_label),
        "rows_missing_smiles": int(missing_smiles),
        "rows_unparseable_smiles": int(unparseable),
        "duplicate_rows_collapsed": duplicated_rows,
        "molecules_with_conflicting_labels": len(conflicted),
        "label_mapping": {str(classes[0]): 0, str(classes[1]): 1},
        "duplicate_policy": on_duplicate,
        "disconnected_policy": on_disconnected,
        "rows_disconnected": int(disconnected),
        "rows_desalted": int(desalted),
        "rows_dropped_disconnected": int(dropped_disconnected),
    }
    kept = [mols[position] for position in frame["_mol_position"]]
    return kept, frame["label"].reset_index(drop=True), report


def featurize(mols: list, featurizer: str, bits: int, radius: int) -> pd.DataFrame:
    """Featurise parsed molecules into a numeric frame, one row per molecule.

    Args:
        mols: RDKit mols, in the order their rows will keep.
        featurizer: ``ecfp``, ``count`` or ``desc``.
        bits: Fingerprint width (``ecfp``, ``count``).
        radius: Morgan radius (``ecfp``, ``count``).

    Returns:
        A DataFrame of float features with deterministic column names and order.
    """
    _, Descriptors, _ = _rdkit()

    if featurizer in ("ecfp", "count"):
        as_bits, as_counts = _morgan_generator(radius, bits)
        encode = as_bits if featurizer == "ecfp" else as_counts
        prefix = "fp" if featurizer == "ecfp" else "fpc"
        matrix = np.vstack([np.asarray(encode(mol), dtype=np.float64) for mol in mols])
        return pd.DataFrame(matrix, columns=[f"{prefix}_{i}" for i in range(matrix.shape[1])])

    # Descriptor names come from RDKit's registry, which is ordered by registration, not
    # alphabetically, and gains entries between versions. Sort them so the column order
    # of a corpus depends on the names present, not on the build's registration order.
    names = sorted(name for name, _ in Descriptors._descList
                   if name not in PATHOLOGICAL_DESCRIPTORS)
    rows = [Descriptors.CalcMolDescriptors(mol) for mol in mols]
    frame = pd.DataFrame(rows).reindex(columns=names)
    return frame.astype(np.float64)


#: A column is reported as heavy-tailed when its largest magnitude exceeds its own 99th
#: percentile by this factor. Flagged, never altered: unlike Ipc (unbounded by
#: construction, see PATHOLOGICAL_DESCRIPTORS), this is a legitimate descriptor with one
#: extreme molecule -- ClinTox's Kappa3 is median 3.6, p99 29, max 185,141 on a single
#: structure whose kappa denominator nearly vanishes. Dropping the column would discard a
#: usable descriptor for the other 1,441 molecules; dropping the molecule would make the
#: desc and ecfp encodings of one task cover DIFFERENT molecules, which is exactly what
#: the single-cluster argument assumes they do not. Clipping is a modelling choice, not a
#: curation one, and an invisible one at that. So it is recorded and printed, and the
#: decision is left to whoever reads it.
HEAVY_TAIL_RATIO = 100.0


def heavy_tailed_columns(X: pd.DataFrame, ratio: float = HEAVY_TAIL_RATIO) -> dict:
    """Columns whose maximum magnitude dwarfs their own 99th percentile.

    Args:
        X: The feature frame, after non-finite and constant columns are dropped.
        ratio: Report a column when max / p99 exceeds this.

    Returns:
        ``{column: {"max": float, "p99": float, "ratio": float}}``, worst first. Columns
        whose p99 is 0 (a sparse indicator) are skipped: every set bit would qualify.
    """
    out = {}
    magnitude = X.abs()
    # interpolation="lower" so the reference is an ACTUAL observed value. The default
    # linear interpolation blends the top two order statistics, which on a small dataset
    # pulls p99 toward the very outlier being measured and hides it: on 100 rows, 99 ones
    # and a single 1e6 interpolate to p99 ~1e4, a ratio of 100 instead of 1e6. The corpus
    # band starts at 50 rows, so that is a reachable size, not a hypothetical.
    p99 = magnitude.quantile(0.99, interpolation="lower")
    for column in X.columns:
        top, cut = float(magnitude[column].max()), float(p99[column])
        if cut <= 0 or top <= 0:
            continue
        if top / cut >= ratio:
            out[str(column)] = {"max": top, "p99": cut, "ratio": round(top / cut, 2)}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["ratio"]))


def scaffolds_of(mols: list) -> list[str]:
    """The Bemis-Murcko scaffold SMILES of each molecule ('' when it has none)."""
    Chem, _, MurckoScaffold = _rdkit()
    out = []
    for mol in mols:
        try:
            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
            out.append(Chem.MolToSmiles(scaffold) if scaffold is not None else "")
        except Exception:  # noqa: BLE001 - a scaffold is a report, never a blocker
            out.append("")
    return out


def subsample(frame: pd.DataFrame, y: pd.Series, scaffold: list[str], max_samples: int,
              seed: int) -> tuple[pd.DataFrame, pd.Series, list[str], dict]:
    """Stratified, seeded reduction to at most ``max_samples`` rows.

    The per-class target keeps the original class ratio (at least one row per class), so
    the subsample is not a different task from the one the source defines.

    Returns:
        (features, labels, scaffolds, a report dict) -- the inputs unchanged when they
        already fit.
    """
    n = len(frame)
    if max_samples <= 0 or n <= max_samples:
        return frame, y, scaffold, {"subsampled": False, "n_before_subsample": int(n)}

    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    classes = sorted(pd.unique(y))
    for index, klass in enumerate(classes):
        positions = np.flatnonzero(y.to_numpy() == klass)
        if index == len(classes) - 1:
            take = max_samples - len(chosen)  # the last class absorbs the rounding
        else:
            take = max(1, int(round(len(positions) * max_samples / n)))
        take = min(take, len(positions))
        chosen.extend(rng.choice(positions, size=take, replace=False).tolist())
    order = np.sort(np.asarray(chosen))  # sorted: the shuffle later owns the row order

    report = {
        "subsampled": True,
        "n_before_subsample": int(n),
        "subsample_seed": int(seed),
        "subsample_policy": "stratified, class ratio preserved, numpy default_rng",
    }
    return (frame.iloc[order].reset_index(drop=True),
            y.iloc[order].reset_index(drop=True),
            [scaffold[i] for i in order],
            report)


def curate_one(path: Path, task: str, featurizer: str, args) -> tuple[pd.DataFrame, dict, list[str]]:
    """Curate one raw table into (dataset frame, meta.yaml payload, scaffold sidecar).

    Args:
        path: The raw ``<task>.csv``.
        task: The task id used in the dataset_id (the file stem, or ``--task-name``).
        featurizer: One of FEATURIZERS.
        args: The parsed command line (widths, seeds, policies, thresholds).

    Returns:
        (curated frame with ``label`` last, meta dict without its sha256, scaffold SMILES
        in row order).

    Raises:
        ValueError: On anything that makes the task unusable; the message names the cause.
    """
    suffix = {"ecfp": f"ecfp{args.fp_bits}", "count": f"cnt{args.fp_bits}", "desc": "desc"}[featurizer]
    dataset_id = f"molnet__{task}_{suffix}"

    smiles, labels, smiles_col, label_col = read_raw(path, args.label)
    mols, y, parse_report = parse_molecules(smiles, labels, args.on_duplicate_smiles,
                                            args.on_disconnected)

    X = featurize(mols, featurizer, args.fp_bits, args.fp_radius)
    p_featurized = int(X.shape[1])
    scaffold = scaffolds_of(mols) if args.scaffold else [""] * len(mols)

    # Non-finite descriptor columns go before the subsample, because which columns are
    # unusable is a property of the featuriser and the molecules, not of the draw.
    non_finite = [c for c in X.columns if not np.isfinite(X[c].to_numpy()).all()]
    if non_finite:
        X = X.drop(columns=non_finite)

    X, y, scaffold, sub_report = subsample(X, y, scaffold, args.max_samples, args.seed)

    # Constant columns AFTER the subsample: a bit set in 3 of 41,000 molecules is almost
    # certainly constant in a 2,000-row draw, and a column that is constant in the data
    # the models actually see is the one worth dropping.
    constant = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    if constant:
        X = X.drop(columns=constant)
    if X.shape[1] == 0:
        raise ValueError("no feature column survives curation")

    # Concatenated rather than assigned: X has up to a few thousand columns, and
    # inserting into a frame that wide triggers pandas' fragmentation warning and a copy.
    curated = pd.concat(
        [X.reset_index(drop=True),
         pd.Series(y.to_numpy(), name="label")], axis=1)

    # Shuffle once, here, and never again -- the same contract as curate.py: it is what
    # makes the inner CV's StratifiedKFold(shuffle=False) safe, and the manifest's sha256
    # pins this exact ordering.
    permutation = np.random.default_rng(args.seed).permutation(len(curated))
    curated = curated.iloc[permutation].reset_index(drop=True)
    scaffold = [scaffold[i] for i in permutation]

    counts = curated["label"].value_counts()
    minority_n = int(counts.min())
    n = len(curated)
    if minority_n < args.min_minority:
        raise ValueError(
            f"minority class {minority_n} < --min-minority {args.min_minority}; "
            "make_splits.py needs k <= minority and the default k is 5"
        )

    unique_scaffolds = sorted(set(s for s in scaffold if s))
    meta = {
        "dataset_id": dataset_id,
        "source": "molnet",
        "task": task,
        "original_file": str(path),
        "original_shape": [int(parse_report["rows_in"]), p_featurized],
        "n": int(n),
        "p": int(curated.shape[1] - 1),
        "label_col_original": label_col,
        "smiles_col_original": smiles_col,
        "class_counts": {int(k): int(v) for k, v in counts.sort_index().items()},
        "minority_n": minority_n,
        "minority_fraction": round(minority_n / n, 6),
        "n_components_max": int(curated.shape[1] - 1),
        # None, and deliberately so even though scaffolds are computed: make_splits.py
        # reads group_col as frame[group_col], a COLUMN OF THE CSV, and qprofiler takes
        # every column but the last as a feature. A scaffold string there would be a
        # near-unique identifier handed to the models. The sidecar holds it instead.
        "group_col": None,
        "family": FAMILY,
        "featurizer": featurizer,
        "fp_bits": int(args.fp_bits) if featurizer != "desc" else None,
        "fp_radius": int(args.fp_radius) if featurizer != "desc" else None,
        "features_before_pruning": p_featurized,
        "dropped_constant_columns": len(constant),
        "dropped_non_finite_columns": non_finite,
        "dropped_pathological_columns": (
            sorted(PATHOLOGICAL_DESCRIPTORS) if featurizer == "desc" else []),
        # The largest feature magnitude that survived. A descriptor block whose scale
        # runs to 1e20 breaks PCA and UMAP whatever the scaler does, so record the number
        # rather than leave the next person to rediscover it (see PATHOLOGICAL_DESCRIPTORS).
        "max_abs_feature": float(np.abs(X.to_numpy()).max()),
        "widest_feature_column": str(X.columns[int(np.abs(X.to_numpy()).max(axis=0).argmax())]),
        # Reported, not altered -- see HEAVY_TAIL_RATIO for why clipping is not curation's
        # call. A non-empty dict here is worth reading before trusting a desc run.
        "heavy_tailed_columns": heavy_tailed_columns(X),
        "molecules": int(n),
        "scaffolds_computed": bool(args.scaffold),
        "distinct_scaffolds": len(unique_scaffolds) if args.scaffold else None,
        "largest_scaffold_share": (
            round(max(scaffold.count(s) for s in unique_scaffolds) / n, 6)
            if unique_scaffolds else None),
        "molecules_without_scaffold": sum(1 for s in scaffold if not s) if args.scaffold else None,
        "curate_seed": int(args.seed),
        "min_minority": int(args.min_minority),
        "max_samples": int(args.max_samples),
        "generator_version": GENERATOR_VERSION,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    meta.update(parse_report)
    meta.update(sub_report)
    return curated, meta, scaffold


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-root", type=Path, required=True,
                        help="directory of RAW MoleculeNet CSVs (one <task>.csv per task, "
                             "a SMILES column and a binary label column) -- what the "
                             "download notebook writes")
    parser.add_argument("--out-root", type=Path, default=None,
                        help="a NEW directory, e.g. $BENCH/data/datasets_molnet -- keep it "
                             "separate from the existing corpus so the two can be "
                             "curated, split and run independently. Required unless "
                             "--list-endpoints is given")
    parser.add_argument("--list-endpoints", action="store_true",
                        help="print the candidate label columns of each selected table "
                             "(measured rows, missing, classes, minority) and exit, "
                             "writing nothing. Use it to pick --label for a multi-task "
                             "table such as tox21 or sider without opening the notebook")
    parser.add_argument("--featurizer", default="ecfp",
                        help=f"comma list of {list(FEATURIZERS)}; each becomes its own "
                             "dataset_id suffix and all of them share family 'molnet' "
                             "(default ecfp)")
    parser.add_argument("--fp-bits", type=int, default=1024,
                        help="fingerprint width for ecfp/count (default 1024)")
    parser.add_argument("--fp-radius", type=int, default=2,
                        help="Morgan radius for ecfp/count; 2 is ECFP4 (default 2)")
    parser.add_argument("--tasks", default=None,
                        help="comma list of file stems to curate (default: every CSV "
                             "under --source-root)")
    parser.add_argument("--label", default=None,
                        help="the label column, needed for multi-task tables (Tox21, "
                             "SIDER, ClinTox); with --label, curate ONE task at a time "
                             "and name it with --task-name")
    parser.add_argument("--task-name", default=None,
                        help="the task id used in the dataset_id (default: the file stem). "
                             "Use it with --label so clintox's two endpoints get distinct "
                             "ids rather than overwriting each other")
    parser.add_argument("--max-samples", type=int, default=2000,
                        help="stratified, seeded subsample above this many rows; 0 keeps "
                             "the native size (default 2000, the corpus band's ceiling)")
    parser.add_argument("--min-minority", type=int, default=5,
                        help="skip a task whose minority class is smaller than this "
                             "(default 5, make_splits.py's default k)")
    parser.add_argument("--on-duplicate-smiles", choices=DUPLICATE_POLICIES,
                        default="drop-conflicts",
                        help="what to do when rows share a canonical SMILES: "
                             "'drop-conflicts' (default) keeps one row per molecule and "
                             "drops those whose rows disagree on the label; 'fail' refuses")
    parser.add_argument("--on-disconnected", choices=DISCONNECTED_POLICIES,
                        default="largest-fragment",
                        help="records whose SMILES holds several fragments (salts, "
                             "hydrates, mixtures): 'largest-fragment' (default) keeps the "
                             "largest by heavy-atom count -- standard QSAR desalting, a "
                             "no-op for connected molecules, and what keeps RDKit's Kier "
                             "shape indices finite (Tox21's [C-]#N.[Cu+] scores Phi 90,564 "
                             "against a p99 of 22.8 without it); 'keep' reproduces "
                             "MoleculeNet exactly, degeneracies included; 'drop' removes "
                             "them, which costs SIDER 12.8%% of its molecules")
    parser.add_argument("--scaffold", action="store_true", default=True,
                        help="write scaffolds.csv beside each dataset (default on)")
    parser.add_argument("--no-scaffold", dest="scaffold", action="store_false",
                        help="skip the Bemis-Murcko scaffold sidecar")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    featurizers = [f.strip() for f in args.featurizer.split(",") if f.strip()]
    unknown = [f for f in featurizers if f not in FEATURIZERS]
    if unknown:
        parser.error(f"--featurizer: unknown {unknown}; choose from {list(FEATURIZERS)}")
    if args.fp_bits < 2:
        parser.error(f"--fp-bits must be at least 2, got {args.fp_bits}")
    if args.task_name and len(featurizers) and args.label is None:
        pass  # --task-name without --label just renames a single-task file; allowed.

    if args.out_root is None and not args.list_endpoints:
        parser.error("--out-root is required (omit it only with --list-endpoints)")

    source_root = args.source_root.resolve()
    if not source_root.is_dir():
        raise SystemExit(f"--source-root is not a directory: {source_root}")

    paths = sorted(source_root.glob("*.csv"))
    if args.tasks:
        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
        by_stem = {p.stem: p for p in paths}
        missing = [t for t in wanted if t not in by_stem]
        if missing:
            raise SystemExit(
                f"--tasks names {missing}, absent from {source_root}; "
                f"available: {sorted(by_stem)[:12]}"
            )
        paths = [by_stem[t] for t in wanted]
    if not paths:
        raise SystemExit(f"no *.csv under {source_root}; run the download notebook first")

    # Listing writes nothing, so it runs before any output directory is resolved: asking
    # which endpoints a table offers must not require naming a place to put datasets.
    if args.list_endpoints:
        frames = [describe_endpoints(path, args.min_minority) for path in paths]
        frames = [f for f in frames if not f.empty]
        if not frames:
            raise SystemExit(f"no candidate label columns in {[p.name for p in paths]}")
        listing = pd.concat(frames, ignore_index=True)
        with pd.option_context("display.max_rows", None, "display.width", 200):
            print(listing.to_string(index=False))
        usable = listing[listing["usable"]]
        print(f"\n{len(usable)} usable endpoint(s) (binary, minority >= "
              f"{args.min_minority}) of {len(listing)} candidate column(s).")
        print("Curate one with:  --tasks <task> --label <label_col> --task-name <task>_<short>")
        print("Counts are of the RAW table: curation additionally drops unparseable SMILES "
              "and collapses duplicate molecules.")
        return 0

    out_root = args.out_root.resolve()
    if out_root == source_root or source_root in out_root.parents:
        raise SystemExit(f"refusing to write inside the source tree: {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    if args.label is not None and len(paths) > 1:
        raise SystemExit(
            f"--label {args.label!r} applies to one table, but {len(paths)} were selected; "
            "narrow with --tasks <stem> and name the result with --task-name"
        )

    rows, failures = [], []
    for path in paths:
        for featurizer in featurizers:
            task = args.task_name or path.stem
            try:
                curated, meta, scaffold = curate_one(path, task, featurizer, args)
            except Exception as error:  # noqa: BLE001 - report every bad task, not just the first
                failures.append({"dataset": f"molnet__{task}", "featurizer": featurizer,
                                 "error": str(error)})
                print(f"  FAIL  molnet__{task} [{featurizer}]: {error}")
                continue

            dataset_id = meta["dataset_id"]
            dataset_dir = out_root / dataset_id
            dataset_dir.mkdir(parents=True, exist_ok=True)
            csv_path = dataset_dir / f"{dataset_id}.csv"
            curated.to_csv(csv_path, index=False)
            meta["sha256"] = sha256_of(csv_path)
            (dataset_dir / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
            if args.scaffold:
                pd.DataFrame({"row": np.arange(len(scaffold)), "scaffold": scaffold}).to_csv(
                    dataset_dir / "scaffolds.csv", index=False)

            rows.append(meta)
            note = f" [{meta['n_before_subsample']} -> {meta['n']}]" if meta.get("subsampled") else ""
            print(f"  ok    {dataset_id:<34} n={meta['n']:<6} p={meta['p']:<6} "
                  f"minority={meta['minority_n']:<5} {featurizer}{note}")
            for column, stats in list(meta["heavy_tailed_columns"].items())[:3]:
                print(f"        heavy tail: {column} max {stats['max']:.6g} is "
                      f"{stats['ratio']:g}x its own p99 ({stats['p99']:.4g}) -- kept")

    if rows:
        curated_now = pd.DataFrame(rows)
        columns = [c for c in ("dataset_id", "task", "featurizer", "n", "p", "minority_n",
                               "minority_fraction", "family", "features_before_pruning",
                               "dropped_constant_columns", "distinct_scaffolds",
                               "largest_scaffold_share", "duplicate_rows_collapsed",
                               "molecules_with_conflicting_labels",
                               "rows_unparseable_smiles", "rows_disconnected",
                               "rows_desalted", "rows_dropped_disconnected",
                               "disconnected_policy", "subsampled",
                               "n_before_subsample", "max_abs_feature",
                               "sha256") if c in curated_now.columns]
        curated_now = curated_now[columns]
        inventory_path = out_root.parent / "inventory_molnet.csv"

        # MERGED, not overwritten. A multi-task table needs one invocation per endpoint
        # (--label names it), so a corpus is normally built by several calls. Overwriting
        # would leave the inventory describing only the last of them, while
        # datasets_molnet/ holds them all -- an inventory that disagrees with the corpus
        # on disk is worse than none, because it is what the run gets reviewed from. Rows
        # this call rewrote replace their earlier version; every other row is kept.
        inventory, carried = curated_now, 0
        if inventory_path.is_file():
            previous = pd.read_csv(inventory_path)
            if "dataset_id" in previous.columns:
                kept = previous[~previous["dataset_id"].isin(curated_now["dataset_id"])]
                carried = len(kept)
                inventory = pd.concat([kept, curated_now], ignore_index=True)
        inventory = inventory.sort_values("dataset_id").reset_index(drop=True)
        inventory.to_csv(inventory_path, index=False)

        # Summarised over THIS call's datasets, which is what the count refers to; the
        # inventory line reports the corpus total separately.
        print(f"\ncurated {len(rows)} dataset(s) into {out_root}")
        print(f"  features        : {curated_now.p.min()}-{curated_now.p.max()} "
              f"(from {curated_now.features_before_pruning.min()}-"
              f"{curated_now.features_before_pruning.max()} before pruning)")
        print(f"  n               : {curated_now.n.min()}-{curated_now.n.max()} molecules")
        print(f"  minority        : {curated_now.minority_n.min()}-{curated_now.minority_n.max()}")
        print(f"  widest feature  : {curated_now.max_abs_feature.max():.6g}")
        dropped = int(curated_now.rows_unparseable_smiles.sum())
        collapsed = int(curated_now.duplicate_rows_collapsed.sum())
        conflicting = int(curated_now.molecules_with_conflicting_labels.sum())
        print(f"  dropped rows    : {dropped} unparseable SMILES, {collapsed} duplicate "
              f"row(s) collapsed, {conflicting} molecule(s) with conflicting labels")
        if "rows_disconnected" in curated_now.columns:
            per_dataset = len(featurizers) or 1
            print(f"  disconnected    : {int(curated_now.rows_disconnected.sum()) // per_dataset}"
                  f" record(s), policy {args.on_disconnected}"
                  f" ({int(curated_now.rows_desalted.sum()) // per_dataset} desalted,"
                  f" {int(curated_now.rows_dropped_disconnected.sum()) // per_dataset} dropped)")
        if bool(curated_now.subsampled.any()):
            subbed = curated_now[curated_now.subsampled]
            print(f"  subsampled      : {len(subbed)} task(s) at seed {args.seed} "
                  f"({', '.join(subbed.dataset_id)})")
        print(f"  inventory       : {inventory_path}"
              + (f"  ({len(inventory)} dataset(s): {carried} from earlier call(s) "
                 f"+ {len(curated_now)} now)" if carried else ""))
        print(f"\n  !! Every meta.yaml carries family: {FAMILY!r}; holdout.py must list it in "
              f"\n     SINGLE_CLUSTER_FAMILY_PREFIXES for these to count as ONE cluster.")
        if args.scaffold:
            print("  !! group_col is None: scaffolds are in scaffolds.csv, NOT in the dataset "
                  "\n     CSV, so these are RANDOM folds. Scaffold-grouped folds need a "
                  "\n     QProfiler change -- see this script's docstring.")

    if failures:
        print(f"\n  FAILURES: {len(failures)}")
        for failure in failures:
            print(f"    {failure['dataset']} [{failure['featurizer']}]: {failure['error']}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
