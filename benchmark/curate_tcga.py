#!/usr/bin/env python3
"""Curate the TCGA RNA-seq (or DNA-methylation) cohorts into the corpus layout.

    python benchmark/curate_tcga.py --source-root /dccstor/cgq4hls/Q/TCGA_data/processed \\
        --out-root $BENCH/data/datasets_tcga

    python benchmark/curate_tcga.py --assay methylation --source-root <METH_DIR> \\
        --labels TCGA-CDR.csv --labels-patient-col bcr_patient_barcode \\
        --labels-cancer-col type --label PFI \\
        --out-root $BENCH/data/datasets_tcgameth --on-duplicate-patient average

``--assay methylation`` is described at the end of this docstring; without it the script
behaves exactly as before, byte for byte.

Writes ``<out-root>/tcga__<CANCER>/tcga__<CANCER>.csv`` plus a ``meta.yaml`` per cancer,
in exactly the shape ``benchmark/make_splits.py`` and
``experiments/pilot10/generate_pilot_configs.py`` already consume -- features first,
label last, one CSV per directory.

Separate from ``curate.py`` rather than a fourth entry in its ``SOURCES``: that script's
work is one-hot encoding, identifier-column detection and a cross-source dedup list, none
of which applies here. A TCGA matrix is numeric throughout, has no identifier columns to
find, and reaches us from one source, so sharing the code would mean sharing the
conditionals rather than the behaviour.

What this does, and the choices it makes
----------------------------------------
* **Transposes.** ``matrices/*.parquet`` is genes x samples (its index holds
  ``ENSG...`` ids); every consumer here wants samples x genes.
* **Joins the labels** from ``splits/split_assignments.csv`` on ``sample_barcode``.
  Samples the matrix does not carry, and samples the label table does not list, are
  dropped and REPORTED -- a silent inner join would change *n* per cancer without
  saying so.
* **Keeps one label.** ``--label PFI_label`` by default. OS_label has missing values in
  every cohort and leaves PRAD with a minority class of 2, which ``make_splits.py``
  rejects outright (it needs ``k <= minority``); run it as a second, separate corpus if
  you want it, and expect fewer cohorts.
* **Selects no genes.** All ~20k protein-coding genes are written, and the pipeline's
  own ``feature_selection`` stage narrows them inside each training fold
  (:mod:`qbiocode.apps.qprofiler.feature_selection`). Doing it here instead would rank
  genes over every row of the file, including the rows each fold is scored on. The
  ``splits/rna/`` selections that ship with the data are not used for the same reason
  the splits themselves are not: see below.
* **Sets ``group_col: null``**, having checked that each sample barcode maps to a
  distinct patient. The upstream processing averaged multi-sample patients, so one row
  is one patient; the check is here because that is an assumption about someone else's
  pipeline and this is the last place it can be caught cheaply.

Why the shipped splits are not used
-----------------------------------
``splits/`` holds 10 independent 80/20 train/test draws per cancer. The corpus protocol
is repeated stratified K-fold: ``make_splits.py`` asserts that each repeat's test folds
*partition* the rows, so every row is a test row exactly once per repeat. Ten overlapping
draws cannot satisfy that, and the paired corpus-level tests downstream depend on it. The
shipped splits also carry no validation rows, which manifest mode needs for tuning.

Running ``make_splits.py`` over these CSVs instead gives the same 3x5 protocol as the
existing 171-dataset corpus, which is the precondition for collating the two together.

DNA methylation (``--assay methylation``)
-----------------------------------------
The same curation, for probe-level beta matrices (Illumina 450k/EPIC: ``cg...`` probes).
What differs, and why:

* **Input.** One matrix per cancer under ``<source-root>/matrices/``, named
  ``<anything>_<CANCER>.<ext>`` with ext ``parquet``, ``csv``, ``tsv`` or ``txt``,
  optionally gzipped. Either orientation; it is detected from the ids (``cg``/``ch.``
  probes on one axis, ``TCGA-`` barcodes on the other) and refused if neither fits.
* **Labels come from a patient-level table** (``--labels``, required), joined on the
  PATIENT: the first 12 characters of a barcode. PFI is a patient-level outcome, and a
  methylation aliquot barcode (``TCGA-XX-XXXX-01A-11D-A10A-05``) is not an RNA sample
  barcode. The corpus is its OWN: a patient needs a methylation sample and a label, not
  an RNA sample. Use the TCGA-CDR clinical table that PFI is defined in (columns
  ``bcr_patient_barcode``, ``type``, ``PFI``) to keep every labelled methylation
  patient; the RNA corpus's ``split_assignments.csv`` also works, but restricts the
  cohorts to patients who also have RNA-seq. ``--labels-patient-col``,
  ``--labels-cancer-col`` and ``--label`` name the columns; csv, tsv or xlsx.
* **Missing values.** Beta matrices have them; QProfiler does not impute. Probes missing
  in more than ``--max-missing`` of a cohort's samples (default 0: any) are dropped, and
  the count is recorded. This looks at missingness only, never at a label or a value, so
  it selects nothing a fold could have learned from. A probe that survives with a gap
  (only possible with ``--max-missing`` > 0) is refused rather than filled.
* **Rounded to 4 decimals** (``--decimals``): a beta value is a fraction in [0, 1]
  measured far more coarsely than that, and the full-precision CSV of ~400k probes is
  several times larger for nothing.
* **Its own ids, family and cluster**: ``tcgameth__<CANCER>``, ``family: tcga_meth``,
  ``inventory_tcgameth.csv`` -- never ``tcga__``, which would collide with the RNA
  cohorts of the same cancers. ``meta_regression`` makes its cohorts ONE cluster of
  their own (one platform, one label definition), separate from the RNA cluster.
* No probe filtering beyond missingness (cross-reactive, SNP or sex-chromosome probes):
  that needs a platform annotation this script does not carry, and the pipeline's
  in-fold ``--n-features`` selection already narrows ~400k probes per training fold.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

#: ``rna_log2tpm_protein_coding_rescaled_<CANCER>.parquet`` -> ``<CANCER>``.
MATRIX_PATTERN = re.compile(r"_([A-Z0-9]+)\.parquet$")
#: The methylation matrices: any of the formats read_methylation reads.
METH_PATTERN = re.compile(r"_([A-Z0-9]+)\.(?:parquet|csv|tsv|txt)(?:\.gz)?$")
#: Illumina probe ids: CpG ('cg'), non-CpG ('ch.'); 'rs' SNP probes are genotype, not
#: methylation, and do not count as probes here.
PROBE_ID = re.compile(r"^(?:cg\d|ch\.)")

#: Per-assay names. 'rna' is the shipped corpus and must not change.
ASSAYS = {
    "rna": {"prefix": "tcga", "family": "tcga_rna", "inventory": "inventory_tcga.csv",
            "splits": "tcga1", "pattern": MATRIX_PATTERN},
    "methylation": {"prefix": "tcgameth", "family": "tcga_meth",
                    "inventory": "inventory_tcgameth.csv", "splits": "tcgameth1",
                    "pattern": METH_PATTERN},
}

#: The label columns the split table carries. PFI is the default: it is complete, while
#: OS_label is missing for 5-45 samples per cohort and leaves PRAD with 2 positives.
LABEL_COLUMNS = ("PFI_label", "OS_label")

#: ``meta_regression.dataset_family`` resolves a cluster per dataset, and 19 cohorts
#: assayed on one platform are not 19 independent datasets. Recorded here so the cluster
#: map generated later (``review_duplicates.py --emit-cluster-map``) can group them, and
#: so the choice is visible in the corpus rather than implicit in an analysis script.
FAMILY = "tcga_rna"

#: What to do when one patient contributes several samples. ``fail`` is the default
#: because the alternative is a decision about someone else's data made silently.
DUPLICATE_POLICIES = ("fail", "average")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_matrix(path: Path) -> pd.DataFrame:
    """One cancer's expression matrix as samples x genes.

    The file is genes x samples -- its index holds ``ENSG...`` ids and its columns hold
    ``TCGA-..`` barcodes -- so this transposes. The orientation is CHECKED rather than
    assumed: a future file written the other way round would otherwise be transposed
    into nonsense, and the error naming both axes is cheaper than discovering it as a
    20k-row dataset with 200 features.
    """
    frame = pd.read_parquet(path)
    index_is_genes = frame.index.astype(str).str.startswith("ENSG").mean() > 0.9
    cols_are_samples = frame.columns.astype(str).str.startswith("TCGA").mean() > 0.9
    if not (index_is_genes and cols_are_samples):
        raise ValueError(
            f"{path.name}: expected genes (ENSG...) on the index and samples (TCGA-...) "
            f"on the columns; got index {list(frame.index[:2])} and columns "
            f"{list(frame.columns[:2])}. Orientation is checked rather than assumed "
            f"because transposing the wrong way round yields a plausible-looking "
            f"matrix with the roles of rows and columns swapped."
        )
    return frame.T


def read_patient_labels(path: Path, cancer_col: str, patient_col: str,
                        label: str) -> pd.DataFrame:
    """A patient-level label table, as ``cancer_type, patient_barcode, <label>``.

    csv, tsv/txt or xlsx (first sheet). Patients with no label are kept here and dropped
    by :func:`curate_one`, which counts them. A patient listed twice must carry one label;
    a table that disagrees with itself is refused rather than resolved.
    """
    name = path.name.lower()
    if name.endswith((".xlsx", ".xls")):
        table = pd.read_excel(path)
    else:
        table = pd.read_csv(path, sep="," if ".csv" in name else "\t")
    missing = [c for c in (cancer_col, patient_col, label) if c not in table.columns]
    if missing:
        raise SystemExit(f"{path}: no column(s) {missing} (has {list(table.columns)[:15]}"
                         f"...); name them with --labels-cancer-col, --labels-patient-col "
                         f"and --label")
    out = pd.DataFrame({"cancer_type": table[cancer_col].astype(str).str.strip(),
                        "patient_barcode": table[patient_col].astype(str).str.strip().str[:12],
                        label: pd.to_numeric(table[label], errors="coerce")})
    per_patient = (out.dropna(subset=[label])
                   .groupby(["cancer_type", "patient_barcode"])[label].nunique())
    if (per_patient > 1).any():
        bad = list(per_patient[per_patient > 1].index[:5])
        raise SystemExit(f"{path}: {label} differs between rows of one patient, e.g. "
                         f"{bad}; it cannot be joined per patient")
    return out


def read_methylation(path: Path) -> pd.DataFrame:
    """One cancer's beta matrix as samples x probes, from parquet, csv or tsv (gz or not).

    Either orientation is accepted and detected from the ids -- downloads differ (GDC and
    Xena both ship probes x samples, other tools the reverse) -- and anything that is not
    clearly probes on one axis and TCGA barcodes on the other is refused, for the reason
    :func:`read_matrix` gives.
    """
    name = path.name.lower()
    if name.endswith(".parquet"):
        frame = pd.read_parquet(path)
    else:
        sep = "," if ".csv" in name else "\t"
        frame = pd.read_csv(path, sep=sep, index_col=0)

    def share(labels, test):
        labels = pd.Index(labels).astype(str)
        return test(labels).mean() if len(labels) else 0.0

    probes = lambda s: s.str.match(PROBE_ID)  # noqa: E731
    tcga = lambda s: s.str.startswith("TCGA-")  # noqa: E731
    if share(frame.index, probes) > 0.9 and share(frame.columns, tcga) > 0.9:
        frame = frame.T
    elif not (share(frame.columns, probes) > 0.9 and share(frame.index, tcga) > 0.9):
        raise ValueError(
            f"{path.name}: expected cg/ch. probe ids on one axis and TCGA- barcodes on "
            f"the other; got index {list(frame.index[:2])} and columns "
            f"{list(frame.columns[:2])}")
    frame.index = frame.index.astype(str)
    if frame.index.duplicated().any():
        raise ValueError(f"{path.name}: {int(frame.index.duplicated().sum())} duplicated "
                         f"sample barcode(s), e.g. {list(frame.index[frame.index.duplicated()][:3])}")
    return frame.apply(pd.to_numeric, errors="coerce")


def sample_type(barcode: str) -> str | None:
    """The TCGA sample-type code of a barcode: ``'01'`` from ``'TCGA-2F-A9KO-01A'``.

    A barcode's fourth field is the sample type (two digits) followed by the vial (a
    letter): ``01`` primary solid tumour, ``02`` recurrent, ``06`` metastatic, ``11``
    solid tissue normal. The distinction is what decides whether two samples of one
    patient may be averaged -- two vials of one tumour are replicates of the same
    tissue, a tumour and a normal are not the same measurement at all.

    Returns:
        str | None: the two-digit code, or None if the barcode does not carry one.
    """
    parts = str(barcode).split("-")
    if len(parts) < 4 or len(parts[3]) < 2 or not parts[3][:2].isdigit():
        return None
    return parts[3][:2]


#: TCGA sample-type codes, in the order one is preferred when a patient has several.
#: Primary solid tumour first: it is what the cohort is about, what the PFI/OS label was
#: defined against, and the only type present for the large majority of patients, so
#: preferring it keeps the corpus homogeneous. Then additional primary, recurrence, and
#: the metastatic codes -- a patient with only a metastasis still contributes one row
#: rather than being dropped.
#:
#:   01 primary solid tumour      05 additional new primary     02 recurrent solid tumour
#:   06 metastatic                07 additional metastatic      11 solid tissue NORMAL
#:
#: 11 is deliberately absent. Healthy tissue carries the patient's outcome label without
#: carrying the tumour the label describes, so it is not an observation of what is being
#: predicted; a cohort offering only normal tissue for a patient drops that patient.
SAMPLE_TYPE_PRECEDENCE = ("01", "05", "02", "06", "07")


def collapse_patients(X, y, patients, policy):
    """One row per patient: one sample type, then the mean of its replicate vials.

    TCGA gives some patients several samples, and they are not interchangeable. The
    fourth field of a barcode is the sample type (:func:`sample_type`), and the real
    cohorts pair a primary tumour with a recurrence (``01`` + ``02``), a metastasis
    (``01`` + ``06``) or an additional primary (``01`` + ``05``). Averaging across those
    would mix two different tumours; keeping both would put two rows of one patient --
    carrying the SAME patient-level label -- on opposite sides of a split.

    So each patient keeps the single most preferred type it offers
    (:data:`SAMPLE_TYPE_PRECEDENCE`), and only genuine replicates of that one type, two
    vials of one tumour, are averaged. Everything dropped is counted and reported.

    The labels need no reconciliation: PFI and OS are patient-level outcomes, so every
    sample of a patient already carries the same value. That is asserted rather than
    assumed, because it is the premise that makes the mean meaningful at all.

    Args:
        X (pandas.DataFrame): samples x genes, indexed by sample barcode.
        y (pandas.Series): the label per sample barcode.
        patients (pandas.Series): the patient barcode per sample barcode.
        policy (str): one of :data:`DUPLICATE_POLICIES`. ``'fail'`` refuses any patient
            with several samples; ``'average'`` applies the rule above.

    Returns:
        (DataFrame, Series, dict): the collapsed matrix and labels, indexed by patient
        barcode, and a report of what was kept and dropped.

    Raises:
        ValueError: under ``'fail'`` when any patient has several samples; under either
            policy when one patient's samples disagree on the label, or when a sample
            carries a type this module does not rank.
    """
    counts = patients.value_counts()
    multi = counts[counts > 1]
    types = pd.Series([sample_type(barcode) for barcode in X.index], index=X.index)
    report = {
        "samples_in": int(len(X)),
        "patients": int(counts.size),
        "patients_collapsed": 0,
        "samples_merged_away": 0,
        "samples_dropped_by_type": 0,
        "patients_dropped_no_usable_type": 0,
        "duplicate_policy": policy,
        "sample_types": {str(code): int(n)
                         for code, n in types.value_counts().sort_index().items()},
    }

    if multi.empty:
        report["duplicate_policy"] = "none needed"
        return X, y, report

    if policy == "fail":
        raise ValueError(
            f"{multi.size} patient(s) contribute several samples "
            f"({int(len(X) - counts.size)} extra rows), so two rows of one patient can "
            f"land on opposite sides of a split. PFI and OS are patient-level outcomes, "
            f"so those rows carry the SAME label and a model that recognises the patient "
            f"recovers it -- which inflates every score. Pass "
            f"--on-duplicate-patient average to keep one sample type per patient "
            f"(primary tumour preferred) and average its replicate vials, or resolve it "
            f"upstream."
        )

    frame = pd.DataFrame({"patient": patients.to_numpy(), "label": y.to_numpy(),
                          "type": types.to_numpy()}, index=X.index)

    disagree = frame.groupby("patient")["label"].nunique()
    if (disagree > 1).any():
        bad = list(disagree[disagree > 1].index[:5])
        raise ValueError(
            f"patient(s) {bad} have samples with DIFFERENT labels, which contradicts "
            f"PFI/OS being patient-level. Averaging would invent a label; resolve this "
            f"in the label table first."
        )

    unranked = sorted(set(frame["type"].dropna()) - set(SAMPLE_TYPE_PRECEDENCE))
    if unranked:
        raise ValueError(
            f"sample type(s) {unranked} are not ranked in SAMPLE_TYPE_PRECEDENCE "
            f"{list(SAMPLE_TYPE_PRECEDENCE)}. Code 11 is solid tissue NORMAL, which "
            f"carries a patient's outcome without carrying the tumour it describes; "
            f"anything else needs a deliberate decision about where it belongs in the "
            f"precedence before these rows can be used."
        )

    rank = {code: position for position, code in enumerate(SAMPLE_TYPE_PRECEDENCE)}
    frame["rank"] = frame["type"].map(rank)
    usable = frame[frame["rank"].notna()]
    report["patients_dropped_no_usable_type"] = int(
        frame["patient"].nunique() - usable["patient"].nunique())

    # The best type each patient offers, then only that type's rows.
    best = usable.groupby("patient")["rank"].min()
    keep_mask = usable["rank"] == usable["patient"].map(best)
    kept = usable[keep_mask]
    report["samples_dropped_by_type"] = int(len(usable) - len(kept))

    kept_counts = kept["patient"].value_counts()
    report["patients_collapsed"] = int((kept_counts > 1).sum())
    report["samples_merged_away"] = int(len(kept) - kept_counts.size)
    report["types_kept"] = {str(code): int(n)
                            for code, n in kept["type"].value_counts().sort_index().items()}

    X_kept = X.loc[kept.index]
    collapsed = X_kept.groupby(kept["patient"].to_numpy(), sort=True).mean()
    labels = y.loc[kept.index].groupby(kept["patient"].to_numpy(), sort=True).first()
    collapsed.index.name = "patient_barcode"
    report["patients"] = int(len(collapsed))
    return collapsed, labels.loc[collapsed.index], report


#: A cohort keeps ONE sample type. The others are dropped whatever their share, because
#: the hazard does not scale with the share: a sample of another tissue carries the
#: cohort's outcome label while being a visibly different measurement, and tissue type is
#: trivially learnable from expression. A model that detects it shifts its prediction and
#: gains accuracy from how the sample was taken rather than from the tumour's biology.
#:
#: Measured on SKCM: 46 primary samples at PFI 0.652 against 259 metastatic at 0.459 --
#: a difference of 0.193, 95% CI [0.043, 0.344], excluding zero.
#:
#: An earlier version of this only acted when the minor types were under 15% of the
#: cohort, so that the 18 nearly-pure cohorts stayed untouched. SKCM's minor share is
#: 47/305 = 0.154, so the guard missed by 0.4 percentage points THE ONE COHORT IT WAS
#: WRITTEN FOR. A threshold picked to leave the clean cases alone is the wrong
#: instrument: what matters is that one dataset is one kind of measurement, and that is
#: true of a cohort losing 15% of its rows as much as of one losing 1%.
#:
#: The cost is reported per cohort, and refused outright past DROP_FRACTION_REFUSE: past
#: that, "which tissue is this cohort" has stopped being a cleanup question and become a
#: decision about what the dataset is.
DROP_FRACTION_REFUSE = 0.40


def dominant_type(types, dataset_id=""):
    """``(code, keep_mask, dropped)``: the cohort's one sample type, and what that excludes.

    The most common type wins and every other is dropped, whatever its share -- see
    :data:`DROP_FRACTION_REFUSE` for why there is no "small enough to keep" case. Ties
    are broken by the code's order in :data:`SAMPLE_TYPE_PRECEDENCE`, so a cohort split
    evenly between a primary and a metastatic set keeps the primary rather than whichever
    happened to sort first.

    Args:
        types (pandas.Series): the sample type per sample, indexed like the matrix.
        dataset_id (str): for the error message.

    Returns:
        (str, pandas.Series, dict): the kept code, a boolean mask, and ``{code: n}`` for
        what the mask excludes.

    Raises:
        ValueError: when keeping one type would discard more than
            :data:`DROP_FRACTION_REFUSE` of the cohort. That is no longer a cleanup
            decision, and the message gives the counts so a person can make it.
    """
    counts = types.value_counts()
    rank = {code: position for position, code in enumerate(SAMPLE_TYPE_PRECEDENCE)}
    # Sort by count descending, then by precedence, so an even split is decided by what
    # the label was defined against rather than by dict order.
    ordered = sorted(counts.items(),
                     key=lambda item: (-item[1], rank.get(str(item[0]), len(rank))))
    main = str(ordered[0][0])
    dropped = {str(code): int(n) for code, n in ordered[1:]}
    minor_total = sum(dropped.values())
    if not minor_total:
        return main, pd.Series(True, index=types.index), {}
    share = minor_total / len(types)
    if share > DROP_FRACTION_REFUSE:
        raise ValueError(
            f"{dataset_id or 'cohort'}: keeping sample type {main!r} would drop "
            f"{minor_total} of {len(types)} samples ({share:.0%}) of type(s) "
            f"{dropped}. A cohort should be one kind of measurement, but discarding "
            f"this much is a decision about what the dataset IS -- split it into one "
            f"dataset per sample type, or choose which to keep, rather than letting "
            f"this script pick the larger half."
        )
    return main, types == main, dropped


def curate_one(matrix_path: Path, labels: pd.DataFrame, label_col: str,
               policy: str = "fail", assay: str = "rna", max_missing: float = 0.0,
               decimals: int | None = None) -> tuple[pd.DataFrame, dict]:
    """``(curated, meta)`` for one cancer: features first, label last.

    Args:
        matrix_path: the cohort's parquet.
        labels: the whole ``split_assignments.csv``, deduplicated to one row per sample.
        label_col: which label column to use.

    Raises:
        ValueError: on a non-binary label, a cohort left with one class, or an
            orientation the matrix check rejects.
    """
    spec = ASSAYS[assay]
    cancer = spec["pattern"].search(matrix_path.name).group(1)
    dataset_id = f"{spec['prefix']}__{cancer}"
    expression = (read_matrix(matrix_path) if assay == "rna"
                  else read_methylation(matrix_path))
    n_genes = expression.shape[1]

    mine = labels[labels["cancer_type"] == cancer]
    if assay == "rna":
        labelled = mine.set_index("sample_barcode")[label_col]
    else:
        # PFI is per patient, and these barcodes are not the RNA table's: join on the
        # patient (first 12 characters), one label per patient (checked in main).
        per_patient = (mine.dropna(subset=[label_col]).drop_duplicates("patient_barcode")
                       .set_index("patient_barcode")[label_col])
        barcodes = pd.Series(expression.index, index=expression.index)
        labelled = barcodes.str[:12].map(per_patient).dropna()

    in_both = expression.index.intersection(labelled.index)
    expr_only = sorted(set(expression.index) - set(labelled.index))
    if assay == "rna":
        label_only = sorted(set(labelled.index) - set(expression.index))
    else:
        label_only = sorted(set(per_patient.index)
                            - set(pd.Index(expression.index).str[:12]))

    y = labelled.loc[in_both]
    # NaN labels are dropped here rather than imputed: a missing outcome is not a class,
    # and the alternative (treating it as negative) would invent censored events.
    missing_label = int(y.isna().sum())
    keep = y.dropna().index
    X = expression.loc[keep]
    y = y.loc[keep].astype(int)

    # One tissue per cohort. A cohort's minor sample types carry the same outcome label
    # while being a different measurement, and the tissue is readable from the
    # expression -- see MINOR_TYPE_FRACTION for the SKCM numbers that motivate this.
    types_here = pd.Series([sample_type(barcode) for barcode in X.index], index=X.index)
    main_type, type_mask, minor_dropped = dominant_type(types_here, dataset_id)
    if minor_dropped:
        X = X.loc[type_mask]
        y = y.loc[type_mask]

    classes = sorted(pd.unique(y))
    if len(classes) != 2:
        raise ValueError(
            f"{dataset_id}: {label_col} has {len(classes)} class(es) {classes} after "
            f"dropping missing values; the evaluation is binary "
            f"(model_evaluation.roc_auc_score)"
        )

    # One row per PATIENT before anything else looks at the matrix. PFI and OS are
    # patient-level outcomes, so two samples of one patient carry the same label; left
    # as separate rows they can straddle a split, and a model that recognises the
    # patient from its expression recovers the label. Averaging replicates is what the
    # upstream processing was documented as doing and demonstrably did not.
    # Indexed by X's CURRENT rows, not by `keep`: the dominant-type filter above may
    # have removed some, and a patients Series longer than X would both mis-align the
    # groupby and leave the reported patient count describing rows that are gone.
    if assay == "rna":
        patients = mine.set_index("sample_barcode").loc[X.index, "patient_barcode"]
    else:
        patients = pd.Series(pd.Index(X.index).str[:12], index=X.index)
    X, y, dup_report = collapse_patients(X, y, patients, policy)

    # Methylation only: probes missing in too many samples go, then nothing may be
    # missing. Missingness, not values or labels, decides -- see the module docstring.
    dropped_missing = 0
    if assay != "rna":
        missing = X.isna().mean()
        sparse = missing[missing > max_missing].index
        dropped_missing = len(sparse)
        X = X.drop(columns=sparse)
        if X.isna().any().any():
            raise ValueError(
                f"{dataset_id}: {int(X.isna().sum().sum())} missing value(s) remain in "
                f"probes kept by --max-missing {max_missing}; QProfiler does not impute, "
                f"and filling them here would use the test rows. Lower --max-missing.")
        if decimals is not None:
            X = X.round(decimals)

    # Genes that are constant across the cohort carry no information and would occupy a
    # qubit or a PCA component for nothing. Dropped AFTER collapsing, because averaging
    # can make a gene constant that was not.
    constant = [column for column in X.columns if X[column].nunique(dropna=False) <= 1]
    if constant:
        X = X.drop(columns=constant)

    curated = X.reset_index(drop=True)
    curated["label"] = y.to_numpy()

    counts = y.value_counts()
    minority_n = int(counts.min())
    meta = {
        "dataset_id": dataset_id,
        "source": spec["prefix"],
        "cancer_type": cancer,
        "original_file": str(matrix_path),
        "original_shape": [int(expression.shape[0]), int(n_genes)],
        "n": int(len(curated)),
        "p": int(X.shape[1]),
        "label_col_original": label_col,
        "class_counts": {int(k): int(v) for k, v in counts.sort_index().items()},
        "minority_n": minority_n,
        "minority_fraction": round(minority_n / len(curated), 6),
        "n_components_max": int(X.shape[1]),
        # None, and now TRUE BY CONSTRUCTION rather than by assumption: collapse_patients
        # has made one row one patient. group_col is not the alternative -- make_splits.py
        # reads it as frame[group_col], i.e. a COLUMN OF THE CSV, where every column but
        # the last is a feature. A patient barcode there would be handed to the models as
        # a near-unique identifier, which is a worse leak than the one it fixes.
        "group_col": None,
        "distinct_patients": int(dup_report["patients"]),
        "samples_before_collapse": int(dup_report["samples_in"]),
        "patients_collapsed": int(dup_report["patients_collapsed"]),
        "samples_merged_away": int(dup_report["samples_merged_away"]),
        "duplicate_policy": dup_report["duplicate_policy"],
        "sample_types": dup_report["sample_types"],
        "sample_types_kept": dup_report.get("types_kept", dup_report["sample_types"]),
        "cohort_sample_type": main_type,
        "minor_types_dropped": minor_dropped,
        "samples_dropped_by_type": int(dup_report["samples_dropped_by_type"]),
        "patients_dropped_no_usable_type": int(
            dup_report["patients_dropped_no_usable_type"]),
        "family": spec["family"] if assay != "rna" else FAMILY,
        "dropped_constant_columns": len(constant),
        "samples_without_expression": len(label_only),
        "samples_without_label": len(expr_only),
        "samples_with_missing_label": missing_label,
    }
    if assay != "rna":
        meta.update({"assay": assay, "label_join": "patient_barcode",
                     "dropped_missing_probes": int(dropped_missing),
                     "max_missing": max_missing, "decimals": decimals})
    # collapse_patients guarantees this; asserted because it is the property every
    # split downstream depends on and it costs nothing to check.
    assert meta["n"] == meta["distinct_patients"], (dataset_id, meta["n"],
                                                    meta["distinct_patients"])
    return curated, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-root", type=Path,
                        default=Path("/dccstor/cgq4hls/Q/TCGA_data/processed"))
    parser.add_argument("--out-root", type=Path, required=True,
                        help="a NEW directory, e.g. $BENCH/data/datasets_tcga -- keep it "
                             "separate from the existing corpus so the two can be "
                             "curated, split and run independently")
    parser.add_argument("--assay", choices=tuple(ASSAYS), default="rna",
                        help="rna (default, the shipped corpus) or methylation: probe "
                             "beta matrices, labels joined per patient from --labels, "
                             "ids tcgameth__<CANCER>")
    parser.add_argument("--labels", type=Path, default=None,
                        help="rna: the split table (default <source-root>/splits/"
                             "split_assignments.csv). methylation (required): a "
                             "patient-level label table, e.g. TCGA-CDR")
    parser.add_argument("--labels-patient-col", default="patient_barcode",
                        help="methylation: the patient barcode column of --labels "
                             "(TCGA-CDR: bcr_patient_barcode)")
    parser.add_argument("--labels-cancer-col", default="cancer_type",
                        help="methylation: the cancer code column of --labels "
                             "(TCGA-CDR: type)")
    parser.add_argument("--max-missing", type=float, default=0.0,
                        help="methylation: drop probes missing in more than this fraction "
                             "of a cohort's samples (default 0: any missing)")
    parser.add_argument("--decimals", type=int, default=4,
                        help="methylation: round beta values to this many decimals "
                             "(default 4)")
    parser.add_argument("--label", default="PFI_label",
                        help=f"the label column: one of {LABEL_COLUMNS} for rna; any binary "
                             f"column of --labels for methylation (TCGA-CDR: PFI)")
    parser.add_argument("--on-duplicate-patient", choices=DUPLICATE_POLICIES,
                        default="fail",
                        help="what to do when one patient contributes several samples. "
                             "'fail' (default) refuses, naming the count; 'average' "
                             "takes the mean of each patient's samples, which is valid "
                             "only for replicates of ONE tissue and is refused when a "
                             "patient's samples span several TCGA sample types")
    parser.add_argument("--min-minority", type=int, default=5,
                        help="skip a cohort whose minority class is smaller than this; "
                             "make_splits.py needs k <= minority and the default k is 5")
    args = parser.parse_args(argv)

    source_root = args.source_root.resolve()
    out_root = args.out_root.resolve()
    if out_root == source_root or source_root in out_root.parents:
        raise SystemExit(f"refusing to write inside the source tree: {out_root}")

    spec = ASSAYS[args.assay]
    if args.assay == "rna" and args.label not in LABEL_COLUMNS:
        parser.error(f"--label must be one of {LABEL_COLUMNS} for rna, got {args.label!r}")
    if args.assay != "rna" and args.labels is None:
        parser.error("--assay methylation needs --labels: a patient-level label table "
                     "(e.g. TCGA-CDR); the corpus is its own, not tied to the RNA patients")
    split_table = (args.labels.resolve() if args.labels
                   else source_root / "splits" / "split_assignments.csv")
    if not split_table.is_file():
        raise SystemExit(f"no label table at {split_table}")
    if args.assay != "rna":
        assignments = read_patient_labels(split_table, args.labels_cancer_col,
                                          args.labels_patient_col, args.label)
    else:
        assignments = pd.read_csv(split_table)
        for column in ("cancer_type", "sample_barcode", "patient_barcode", args.label):
            if column not in assignments.columns:
                raise SystemExit(f"{split_table}: no {column!r} column "
                                 f"(has {list(assignments.columns)})")
        # The table has one row per (cancer, split, sample) -- 10 splits means 10
        # identical label rows per sample. One row per sample is what the join needs;
        # taking the first is safe only if they agree, which is checked rather than
        # assumed.
        per_sample = assignments.drop_duplicates(subset=["cancer_type", "sample_barcode"])
        disagreeing = (assignments.groupby(["cancer_type", "sample_barcode"])[args.label]
                       .nunique(dropna=False))
        if (disagreeing > 1).any():
            bad = list(disagreeing[disagreeing > 1].index[:5])
            raise SystemExit(f"{split_table}: {args.label} differs between split rows of "
                             f"the same sample, e.g. {bad}")

    if args.assay == "rna":
        matrices = sorted((source_root / "matrices").glob("*.parquet"))
    else:
        matrices = sorted(p for p in (source_root / "matrices").iterdir()
                          if p.is_file() and METH_PATTERN.search(p.name))
    if not matrices:
        raise SystemExit(f"no matrices under {source_root / 'matrices'} "
                         + ("(*.parquet)" if args.assay == "rna" else
                            "(<anything>_<CANCER>.parquet|csv|tsv|txt[.gz])"))
    out_root.mkdir(parents=True, exist_ok=True)

    rows, skipped, failures = [], [], []
    for path in matrices:
        match = spec["pattern"].search(path.name)
        if not match:
            failures.append((path.name, "file name does not end _<CANCER>.parquet"))
            continue
        try:
            curated, meta = (
                curate_one(path, per_sample, args.label, args.on_duplicate_patient)
                if args.assay == "rna" else
                curate_one(path, assignments, args.label, args.on_duplicate_patient,
                           assay=args.assay, max_missing=args.max_missing,
                           decimals=args.decimals))
        except Exception as error:  # noqa: BLE001 - report every cohort, fail at the end
            failures.append((path.name, str(error)))
            print(f"  FAIL     {path.name}: {error}")
            continue

        if meta["minority_n"] < args.min_minority:
            skipped.append((meta["dataset_id"], meta["minority_n"]))
            print(f"  skip     {meta['dataset_id']:<14} minority={meta['minority_n']} "
                  f"< --min-minority={args.min_minority}: make_splits.py needs "
                  f"k <= minority")
            continue

        dataset_dir = out_root / meta["dataset_id"]
        dataset_dir.mkdir(parents=True, exist_ok=True)
        csv_path = dataset_dir / f"{meta['dataset_id']}.csv"
        curated.to_csv(csv_path, index=False)
        meta["sha256"] = sha256_of(csv_path)
        (dataset_dir / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
        rows.append(meta)
        note = ""
        if meta["samples_without_expression"] or meta["samples_with_missing_label"]:
            note = (f"  [-{meta['samples_without_expression']} no expression, "
                    f"-{meta['samples_with_missing_label']} no label]")
        print(f"  ok       {meta['dataset_id']:<14} n={meta['n']:<5} p={meta['p']:<6} "
              f"minority={meta['minority_n']:<4}{note}")

    # One CSV per directory: QProfiler globs folder_path for *.csv, so a second file
    # there would be re-split and reported as its own dataset.
    for dataset_dir in sorted(out_root.iterdir()):
        if dataset_dir.is_dir():
            found = sorted(p.name for p in dataset_dir.glob("*.csv"))
            if len(found) != 1:
                raise SystemExit(f"{dataset_dir} holds {len(found)} csv files ({found})")

    if rows:
        inventory = pd.DataFrame(rows)
        inventory.to_csv(out_root.parent / spec["inventory"], index=False)
        print(f"\ncurated {len(rows)} cohort(s) to {out_root}")
        print(f"  label           : {args.label}")
        print(f"  features        : {inventory.p.min()}-{inventory.p.max()} genes "
              f"(no selection here; the pipeline's feature_selection stage narrows "
              f"these inside each training fold)")
        print(f"  n               : {inventory.n.min()}-{inventory.n.max()} samples")
        print(f"  minority        : {inventory.minority_n.min()}-"
              f"{inventory.minority_n.max()}")
        merged = int(inventory.samples_merged_away.sum())
        by_type = int(inventory.samples_dropped_by_type.sum())
        if merged or by_type:
            print(f"  patients        : one row is now one patient -- "
                  f"{by_type} sample(s) dropped as a less-preferred sample type "
                  f"(primary tumour preferred), {merged} replicate vial(s) averaged "
                  f"into {int(inventory.patients_collapsed.sum())} patient(s)")
            kept = {}
            for mapping in inventory.sample_types_kept:
                for code, n in dict(mapping).items():
                    kept[code] = kept.get(code, 0) + int(n)
            print(f"  sample types    : {dict(sorted(kept.items()))} "
                  f"(01 primary, 05 add. primary, 02 recurrent, 06/07 metastatic)")
        mixed = inventory[inventory.minor_types_dropped.astype(str) != "{}"]
        for row in mixed.itertuples():
            print(f"  !! {row.dataset_id}: kept sample type {row.cohort_sample_type!r} "
                  f"and dropped {row.minor_types_dropped} -- a cohort's minor tissue "
                  f"types carry the same outcome label while being readable from the "
                  f"expression")
        print(f"  dropped samples : {int(inventory.samples_without_expression.sum())} "
              f"labelled but not in a matrix, "
              f"{int(inventory.samples_with_missing_label.sum())} with a missing label, "
              f"{int(inventory.samples_without_label.sum())} measured but unlabelled")
        print(f"  inventory       : {out_root.parent / spec['inventory']}")
        print(f"\n!! These {len(rows)} cohorts share one assay platform and are NOT "
              f"independent datasets.\n"
              f"!! Every meta.yaml carries family: "
              f"{spec['family'] if args.assay != 'rna' else FAMILY!r}; group them into one "
              f"cluster before any\n"
              f"!! corpus-level test, or G is inflated by {len(rows) - 1} and every "
              f"cluster-robust interval\n"
              f"!! narrows spuriously.")
        print(f"\nnext: python benchmark/make_splits.py --datasets {out_root} "
              f"--out <BENCH>/data/splits/{spec['splits']}")
    if skipped:
        print(f"\nskipped {len(skipped)} cohort(s) for too small a minority class: "
              f"{skipped}")
    if failures:
        print(f"\n!! {len(failures)} cohort(s) FAILED:")
        for name, error in failures:
            print(f"     {name}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
