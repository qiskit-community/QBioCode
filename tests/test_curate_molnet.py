"""benchmark/curate_molnet.py writes a corpus make_splits.py and QProfiler can consume.

The properties pinned here are the ones a downstream step silently depends on:

  1. **The corpus contract.** ``<out>/<id>/<id>.csv`` with an integer ``label`` in {0, 1}
     last, every other column numeric and finite, plus a ``meta.yaml`` whose ``sha256``
     is the CSV's -- make_splits.py refuses a dataset whose hash has moved.
  2. **Duplicate molecules cannot straddle a fold.** One canonical SMILES is one row; a
     molecule whose rows disagree on the label is dropped, and both counts are reported.
  3. **Determinism.** Same inputs, identical CSV bytes, so the recorded sha256 identifies
     the data.
  4. **The scaffold stays out of the features.** ``group_col`` is None and no column of
     the CSV is a SMILES string -- qprofiler takes every column but the last as a feature.
  5. **The subsample is recorded**, not just applied.

benchmark/ is not a package: the script is loaded by path.
"""

import importlib.util
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

BENCHMARK = pathlib.Path(__file__).resolve().parents[1] / "benchmark"
SCRIPT = BENCHMARK / "curate_molnet.py"

pytestmark = [
    pytest.mark.skipif(not SCRIPT.is_file(), reason="benchmark/curate_molnet.py not in this checkout"),
    pytest.mark.skipif(importlib.util.find_spec("rdkit") is None, reason="needs RDKit"),
]

#: Small, valid, distinct molecules. Written as the raw tables MoleculeNet ships: a
#: SMILES column and a binary label column.
SMILES = [
    "CCO", "CCN", "CCC", "c1ccccc1", "CC(=O)O", "CCOCC", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(C)O", "CCCCO", "c1ccncc1", "CC(=O)N", "CCBr", "CCCl", "C1CCCCC1", "CC#N",
    "CCS", "CC(C)(C)O", "c1ccc2ccccc2c1", "CCCCCC", "OCC(O)CO",
]


def _raw(directory, stem="bace", smiles=None, labels=None, extra=None):
    """One raw task table under ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    smiles = list(SMILES) if smiles is None else list(smiles)
    if labels is None:
        labels = [i % 2 for i in range(len(smiles))]
    frame = pd.DataFrame({"smiles": smiles, "Class": labels})
    if extra:
        for name, values in extra.items():
            frame[name] = values
    path = directory / f"{stem}.csv"
    frame.to_csv(path, index=False)
    return path


def _run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)],
                          capture_output=True, text=True)


def _curate(tmp_path, *extra, stem="bace", **kwargs):
    """Curate a default raw table and return (out_root, dataset_dir, meta)."""
    src = tmp_path / "raw"
    _raw(src, stem=stem, **kwargs)
    out = tmp_path / "datasets_molnet"
    done = _run("--source-root", src, "--out-root", out, *extra)
    assert done.returncode == 0, done.stdout + done.stderr
    directories = sorted(d for d in out.iterdir() if d.is_dir())
    assert len(directories) == 1, [d.name for d in directories]
    meta = yaml.safe_load((directories[0] / "meta.yaml").read_text())
    return out, directories[0], meta


# 1. The corpus contract -------------------------------------------------------------

def test_writes_the_corpus_layout_with_a_matching_sha256(tmp_path):
    import hashlib

    out, directory, meta = _curate(tmp_path)
    assert directory.name == "molnet__bace_ecfp1024" == meta["dataset_id"]
    csv_path = directory / f"{meta['dataset_id']}.csv"
    assert csv_path.is_file()

    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert meta["sha256"] == digest, "meta.yaml's sha256 is not the CSV's"

    frame = pd.read_csv(csv_path)
    assert frame.columns[-1] == "label"
    assert sorted(frame["label"].unique()) == [0, 1]
    assert frame["label"].dtype.kind in "iu"
    assert len(frame) == meta["n"] and frame.shape[1] - 1 == meta["p"]
    features = frame.iloc[:, :-1]
    assert all(pd.api.types.is_numeric_dtype(features[c]) for c in features.columns)
    assert np.isfinite(features.to_numpy()).all()
    assert (out.parent / "inventory_molnet.csv").is_file()


def test_meta_carries_the_fields_make_splits_and_holdout_read(tmp_path):
    _, _, meta = _curate(tmp_path)
    for key in ("dataset_id", "n", "p", "sha256", "group_col", "family",
                "class_counts", "minority_n", "n_components_max"):
        assert key in meta, f"meta.yaml is missing {key}"
    assert meta["group_col"] is None
    assert meta["family"] == "molnet"
    assert meta["n_components_max"] == meta["p"]


def test_family_is_one_cluster_in_the_holdout_draw():
    spec = importlib.util.spec_from_file_location("holdout_under_test", BENCHMARK / "holdout.py")
    holdout = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(holdout)
    assert "molnet".startswith(holdout.SINGLE_CLUSTER_FAMILY_PREFIXES), (
        "curate_molnet.py's family must be one cluster, or two encodings of one task "
        "fall on opposite sides of the hold-out"
    )


def test_the_split_manifest_generator_accepts_the_output(tmp_path):
    pytest.importorskip("sklearn")
    # make_splits.py reads its manifests back through qbiocode.apps.qprofiler, so this
    # check needs the package importable -- not just the benchmark script.
    pytest.importorskip("qbiocode.apps.qprofiler.split_manifest",
                        reason="needs the qbiocode package (qiskit) importable")
    out, _, meta = _curate(tmp_path, "--min-minority", "3")
    spec = importlib.util.spec_from_file_location("make_splits_under_test",
                                                  BENCHMARK / "make_splits.py")
    make_splits = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_splits)

    manifest, records = make_splits.split_one(out / meta["dataset_id"], k=3, seed=42, repeats=1)
    assert manifest["sha256"] == meta["sha256"]
    assert manifest["group_col"] is None
    assert len(records) == 3


# 2. Duplicate molecules --------------------------------------------------------------

def test_duplicate_smiles_collapse_to_one_row(tmp_path):
    # 'OCC' and 'CCO' are the same molecule written two ways, with the same label.
    smiles = list(SMILES) + ["OCC"]
    labels = [i % 2 for i in range(len(SMILES))] + [SMILES.index("CCO") % 2]
    _, _, meta = _curate(tmp_path, smiles=smiles, labels=labels)
    assert meta["duplicate_rows_collapsed"] == 1
    assert meta["molecules_with_conflicting_labels"] == 0
    assert meta["n"] == len(SMILES)


def test_a_molecule_whose_rows_disagree_is_dropped_entirely(tmp_path):
    smiles = list(SMILES) + ["OCC"]
    labels = [i % 2 for i in range(len(SMILES))] + [1 - SMILES.index("CCO") % 2]
    _, _, meta = _curate(tmp_path, smiles=smiles, labels=labels, extra=None)
    assert meta["molecules_with_conflicting_labels"] == 1
    # Both rows go: neither label for that molecule is defensible.
    assert meta["n"] == len(SMILES) - 1


def test_fail_policy_refuses_duplicates(tmp_path):
    src = tmp_path / "raw"
    _raw(src, smiles=list(SMILES) + ["OCC"],
         labels=[i % 2 for i in range(len(SMILES))] + [0])
    done = _run("--source-root", src, "--out-root", tmp_path / "out",
                "--on-duplicate-smiles", "fail")
    assert done.returncode == 1
    assert "duplicate" in (done.stdout + done.stderr).lower()


def test_unparseable_smiles_are_dropped_and_counted(tmp_path):
    smiles = list(SMILES) + ["not-a-molecule", "C(C(C"]
    labels = [i % 2 for i in range(len(SMILES))] + [0, 1]
    _, _, meta = _curate(tmp_path, smiles=smiles, labels=labels)
    assert meta["rows_unparseable_smiles"] == 2
    assert meta["n"] == len(SMILES)


def test_rows_without_a_label_are_dropped_and_counted(tmp_path):
    smiles = list(SMILES)
    labels = [i % 2 for i in range(len(SMILES))]
    labels[3] = None
    _, _, meta = _curate(tmp_path, smiles=smiles, labels=labels)
    assert meta["rows_missing_label"] == 1
    assert meta["n"] == len(SMILES) - 1


# 3. Determinism ------------------------------------------------------------------------

def test_two_runs_produce_identical_csv_bytes(tmp_path):
    src = tmp_path / "raw"
    _raw(src)
    first, second = tmp_path / "a", tmp_path / "b"
    for out in (first, second):
        done = _run("--source-root", src, "--out-root", out)
        assert done.returncode == 0, done.stdout + done.stderr
    name = "molnet__bace_ecfp1024"
    assert (first / name / f"{name}.csv").read_bytes() == (second / name / f"{name}.csv").read_bytes()
    metas = [yaml.safe_load((d / name / "meta.yaml").read_text()) for d in (first, second)]
    assert metas[0]["sha256"] == metas[1]["sha256"]


# 4. The scaffold stays out of the features ---------------------------------------------

def test_scaffolds_go_to_a_sidecar_never_into_the_features(tmp_path):
    _, directory, meta = _curate(tmp_path)
    sidecar = directory / "scaffolds.csv"
    assert sidecar.is_file(), "the scaffold sidecar is what a grouped-split change reads"
    scaffolds = pd.read_csv(sidecar, keep_default_na=False)
    assert list(scaffolds.columns) == ["row", "scaffold"]
    assert len(scaffolds) == meta["n"], "the sidecar must be in dataset row order"

    frame = pd.read_csv(directory / f"{meta['dataset_id']}.csv")
    assert "scaffold" not in frame.columns
    # Every feature column numeric: a SMILES string among them would be handed to the
    # models as a near-unique identifier (qprofiler: X = rawdata.iloc[:, :-1]).
    assert all(pd.api.types.is_numeric_dtype(frame[c]) for c in frame.columns[:-1])
    assert meta["scaffolds_computed"] is True
    assert meta["distinct_scaffolds"] >= 1


def test_no_scaffold_skips_the_sidecar(tmp_path):
    _, directory, meta = _curate(tmp_path, "--no-scaffold")
    assert not (directory / "scaffolds.csv").exists()
    assert meta["scaffolds_computed"] is False


# 5. Featurisation and the subsample -----------------------------------------------------

def test_dead_fingerprint_bits_are_dropped_and_counted(tmp_path):
    _, _, meta = _curate(tmp_path, "--fp-bits", "1024")
    assert meta["features_before_pruning"] == 1024
    # 20 tiny molecules cannot set most of 1024 bits; what survives is far narrower.
    assert meta["p"] < 1024
    assert meta["dropped_constant_columns"] == 1024 - meta["p"]
    assert meta["fp_bits"] == 1024 and meta["fp_radius"] == 2


def test_each_featurizer_gets_its_own_dataset_id_and_one_family(tmp_path):
    src = tmp_path / "raw"
    _raw(src)
    out = tmp_path / "out"
    done = _run("--source-root", src, "--out-root", out, "--featurizer", "ecfp,desc",
                "--fp-bits", "256")
    assert done.returncode == 0, done.stdout + done.stderr
    names = sorted(d.name for d in out.iterdir() if d.is_dir())
    assert names == ["molnet__bace_desc", "molnet__bace_ecfp256"]
    families = {yaml.safe_load((out / n / "meta.yaml").read_text())["family"] for n in names}
    assert families == {"molnet"}


def test_descriptor_columns_that_are_not_finite_are_dropped_whole(tmp_path):
    _, directory, meta = _curate(tmp_path, "--featurizer", "desc")
    frame = pd.read_csv(directory / f"{meta['dataset_id']}.csv")
    assert np.isfinite(frame.iloc[:, :-1].to_numpy()).all()
    assert meta["featurizer"] == "desc" and meta["fp_bits"] is None
    assert isinstance(meta["dropped_non_finite_columns"], list)


# 5b. Disconnected records (salts, hydrates, mixtures) --------------------------------

@pytest.mark.parametrize("featurizer", ["ecfp", "count", "desc"])
def test_desalting_a_ring_containing_salt_works_in_every_featurizer(tmp_path, featurizer):
    # Regression: desalting once used GetMolFrags(sanitizeFrags=False), whose fragments
    # carry no initialised RingInfo. The Morgan generator queries it and the descriptor
    # block does not, so ecfp/count died with "RingInfo not initialized" on the first
    # RING-CONTAINING salt while desc sailed through. Acyclic salts (CCO.Cl, [C-]#N.[Cu+])
    # do not reproduce it -- Morgan only asks about rings when there are rings -- so the
    # fixture has to carry a ring, and every featuriser has to be exercised.
    smiles = list(SMILES) + [
        "c1ccccc1C(=O)[O-].[Na+]",          # sodium benzoate
        "C1CCNCC1.Cl",                      # piperidine hydrochloride
        "c1ccc2ccccc2c1.O.O",               # naphthalene dihydrate
    ]
    labels = [i % 2 for i in range(len(SMILES))] + [0, 1, 0]
    _, directory, meta = _curate(tmp_path, "--featurizer", featurizer, "--fp-bits", "256",
                                 smiles=smiles, labels=labels)
    assert meta["rows_desalted"] == 3
    frame = pd.read_csv(directory / f"{meta['dataset_id']}.csv")
    assert len(frame) == meta["n"]
    assert np.isfinite(frame.iloc[:, :-1].to_numpy()).all()
    # The ring survived desalting: a benzene ring sets Morgan bits, and a fingerprint of
    # all zeros would mean the fragment came back stripped or unsanitised.
    assert frame.iloc[:, :-1].to_numpy().any()


def test_desalting_keeps_the_largest_fragment_and_is_a_noop_otherwise(tmp_path):
    # [C-]#N.[Cu+] scores Phi 90,564 as written (Kier's kappa divides by a 2-bond path
    # count that is zero across fragments) and 0.4 as its largest fragment. Connected
    # molecules must come through untouched.
    smiles = list(SMILES) + ["[C-]#N.[Cu+]", "O.O.O.[Mg+2]"]
    labels = [i % 2 for i in range(len(SMILES))] + [0, 1]
    _, directory, meta = _curate(tmp_path, "--featurizer", "desc",
                                 smiles=smiles, labels=labels)
    assert meta["disconnected_policy"] == "largest-fragment"
    assert meta["rows_disconnected"] == 2
    assert meta["rows_desalted"] == 2
    assert meta["rows_dropped_disconnected"] == 0
    # Both records are kept -- desalting edits a molecule, it does not remove a row.
    assert meta["n"] == len(SMILES) + 2
    frame = pd.read_csv(directory / f"{meta['dataset_id']}.csv")
    assert np.isfinite(frame.iloc[:, :-1].to_numpy()).all()


def test_desalting_is_the_default_and_tames_the_kier_indices(tmp_path):
    smiles = list(SMILES) + ["[C-]#N.[Cu+]"]
    labels = [i % 2 for i in range(len(SMILES))] + [0]

    desalted = tmp_path / "desalted"
    _, written, meta = _curate(desalted, "--featurizer", "desc",
                               smiles=smiles, labels=labels)
    kept = tmp_path / "kept"
    _, written_kept, meta_kept = _curate(kept, "--featurizer", "desc",
                                        "--on-disconnected", "keep",
                                        smiles=smiles, labels=labels)
    assert meta_kept["disconnected_policy"] == "keep"
    # The whole point: the default must be the sane one, not the faithful-to-upstream one.
    assert meta["max_abs_feature"] < meta_kept["max_abs_feature"]


def test_drop_policy_removes_disconnected_records(tmp_path):
    smiles = list(SMILES) + ["[C-]#N.[Cu+]", "O.O.O.[Mg+2]"]
    labels = [i % 2 for i in range(len(SMILES))] + [0, 1]
    _, _, meta = _curate(tmp_path, "--on-disconnected", "drop",
                         smiles=smiles, labels=labels)
    assert meta["rows_dropped_disconnected"] == 2
    assert meta["rows_desalted"] == 0
    assert meta["n"] == len(SMILES)
    # A dropped salt is not an unparseable SMILES; the two counts must not be conflated.
    assert meta["rows_unparseable_smiles"] == 0


def test_desalting_lets_a_salt_and_its_parent_collapse_as_duplicates(tmp_path):
    # Desalting runs BEFORE canonicalisation, so a drug and its hydrochloride become one
    # molecule -- which is what they are for property prediction. Left as written they
    # would be two rows that could straddle a fold boundary.
    smiles = list(SMILES) + ["CCO.Cl"]
    labels = [i % 2 for i in range(len(SMILES))] + [SMILES.index("CCO") % 2]
    _, _, meta = _curate(tmp_path, smiles=smiles, labels=labels)
    assert meta["rows_desalted"] == 1
    assert meta["duplicate_rows_collapsed"] == 1
    assert meta["n"] == len(SMILES)


def test_the_unbounded_Ipc_descriptor_is_dropped_but_AvgIpc_is_kept(tmp_path):
    # Ipc is a product over the characteristic polynomial and reaches 1.59e20 on BACE,
    # against 3.6e3 for the next-largest descriptor. One such column dominates the
    # covariance PCA diagonalises and the distances UMAP builds, and standard scaling
    # does not rescue it. AvgIpc is the same quantity per atom, so nothing is lost.
    _, directory, meta = _curate(tmp_path, "--featurizer", "desc")
    frame = pd.read_csv(directory / f"{meta['dataset_id']}.csv")
    assert "Ipc" not in frame.columns
    assert "Ipc" in meta["dropped_pathological_columns"]
    assert "AvgIpc" in frame.columns, "the bounded twin must be kept, not dropped with it"


def test_Kappa3_is_dropped_but_the_other_shape_indices_are_kept(tmp_path):
    # Kappa3 divides by the 3-bond path count, which is 0 for compact molecules
    # (tert-butylamine, tetramethylammonium): 1.7% of Tox21, returned as a huge number
    # rather than NaN, so the non-finite filter cannot catch it.
    _, directory, meta = _curate(tmp_path, "--featurizer", "desc")
    frame = pd.read_csv(directory / f"{meta['dataset_id']}.csv")
    assert "Kappa3" not in frame.columns
    assert "Kappa3" in meta["dropped_pathological_columns"]
    for retained in ("Kappa1", "Kappa2"):
        assert retained in frame.columns, f"{retained} is defined for parsed molecules"


def test_feature_magnitudes_are_recorded_and_sane(tmp_path):
    for featurizer, ceiling in (("desc", 1e6), ("ecfp", 1.0)):
        directory = tmp_path / featurizer
        _, written, meta = _curate(directory, "--featurizer", featurizer, "--fp-bits", "256")
        frame = pd.read_csv(written / f"{meta['dataset_id']}.csv")
        features = frame.iloc[:, :-1].to_numpy()
        assert meta["max_abs_feature"] == pytest.approx(np.abs(features).max())
        assert meta["widest_feature_column"] in frame.columns
        # A block whose scale runs past this is unusable for PCA/UMAP whatever the
        # scaler does; the constant exists so a new RDKit descriptor cannot slip one in.
        # Inclusive: a set ECFP bit is exactly 1.0.
        assert meta["max_abs_feature"] <= ceiling, (
            f"{featurizer}: {meta['widest_feature_column']} reaches "
            f"{meta['max_abs_feature']:.3g}"
        )


def test_heavy_tailed_columns_are_reported_and_kept(tmp_path):
    # Unlike Ipc, a heavy tail is a legitimate descriptor with one extreme molecule
    # (ClinTox's Kappa3: median 3.6, p99 29, max 185,141 on one structure). Dropping the
    # column would cost the other 1,441 molecules a usable feature, and dropping the
    # molecule would make desc and ecfp cover different molecules. So: flag, don't touch.
    spec = importlib.util.spec_from_file_location("curate_molnet_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    frame = pd.DataFrame({
        "tame": list(range(100)),
        "spiky": [1.0] * 99 + [1e6],     # p99 ~1, max 1e6
        "sparse": [0.0] * 99 + [1.0],    # p99 == 0: skipped, or every bit would qualify
    })
    found = mod.heavy_tailed_columns(frame)
    assert "spiky" in found and "tame" not in found and "sparse" not in found
    assert found["spiky"]["ratio"] >= 100


def test_a_heavy_tail_is_recorded_in_meta_without_changing_the_data(tmp_path):
    src = tmp_path / "raw"
    _raw(src)
    out = tmp_path / "out"
    done = _run("--source-root", src, "--out-root", out, "--featurizer", "desc")
    assert done.returncode == 0, done.stdout + done.stderr
    meta = yaml.safe_load((out / "molnet__bace_desc" / "meta.yaml").read_text())
    assert isinstance(meta["heavy_tailed_columns"], dict)
    frame = pd.read_csv(out / "molnet__bace_desc" / "molnet__bace_desc.csv")
    # Every flagged column is still present and unmodified -- flagging is not filtering.
    for column in meta["heavy_tailed_columns"]:
        assert column in frame.columns


def test_subsample_is_stratified_and_its_seed_recorded(tmp_path):
    # 24 molecules at a 2:1 ratio, capped at 12.
    smiles = list(SMILES) + ["CCCCCCC", "CCCCCCCC", "CCCCCCCCC", "CCCCCCCCCC"]
    labels = [0] * 16 + [1] * 8
    _, _, meta = _curate(tmp_path, "--max-samples", "12", "--min-minority", "3",
                         smiles=smiles, labels=labels)
    assert meta["subsampled"] is True
    assert meta["n_before_subsample"] == 24 and meta["n"] == 12
    assert meta["subsample_seed"] == meta["curate_seed"] == 42
    # The class ratio is preserved, so the subsample is the same task: 2:1 -> 8 and 4.
    assert meta["class_counts"] == {0: 8, 1: 4}


def test_native_size_is_kept_when_the_cap_is_zero(tmp_path):
    _, _, meta = _curate(tmp_path, "--max-samples", "0")
    assert meta["subsampled"] is False
    assert meta["n"] == len(SMILES)


# 6. Multi-task tables and refusals --------------------------------------------------------

def test_a_multi_task_table_refuses_to_guess_the_endpoint(tmp_path):
    src = tmp_path / "raw"
    _raw(src, stem="clintox", extra={"FDA_APPROVED": [i % 2 for i in range(len(SMILES))]})
    done = _run("--source-root", src, "--out-root", tmp_path / "out")
    assert done.returncode == 1
    combined = done.stdout + done.stderr
    assert "--label" in combined and "label columns" in combined


def test_label_and_task_name_select_one_endpoint(tmp_path):
    src = tmp_path / "raw"
    _raw(src, stem="clintox", extra={"FDA_APPROVED": [i % 2 for i in range(len(SMILES))]})
    out = tmp_path / "out"
    done = _run("--source-root", src, "--out-root", out, "--label", "FDA_APPROVED",
                "--task-name", "clintox_fda", "--fp-bits", "256")
    assert done.returncode == 0, done.stdout + done.stderr
    meta = yaml.safe_load((out / "molnet__clintox_fda_ecfp256" / "meta.yaml").read_text())
    assert meta["label_col_original"] == "FDA_APPROVED" and meta["task"] == "clintox_fda"


def test_bace_resolves_its_label_among_many_descriptor_columns(tmp_path):
    # The real bace.csv ships 595 columns: 590 pre-computed descriptors, CID, Model,
    # pIC50 and Class. "the one remaining candidate" never resolves there, so the known
    # label is what makes the common case work without --label.
    src = tmp_path / "raw"
    noise = {f"desc_{i}": list(range(len(SMILES))) for i in range(8)}
    noise["pIC50"] = [4.0 + i * 0.1 for i in range(len(SMILES))]
    noise["CID"] = list(range(len(SMILES)))
    _raw(src, stem="bace", extra=noise)
    out = tmp_path / "out"
    done = _run("--source-root", src, "--out-root", out, "--fp-bits", "256")
    assert done.returncode == 0, done.stdout + done.stderr
    meta = yaml.safe_load((out / "molnet__bace_ecfp256" / "meta.yaml").read_text())
    assert meta["label_col_original"] == "Class"
    # Features come from the SMILES, never from the table's own descriptor columns.
    frame = pd.read_csv(out / "molnet__bace_ecfp256" / "molnet__bace_ecfp256.csv")
    assert not any(c.startswith("desc_") or c == "pIC50" for c in frame.columns)


def test_a_column_that_leaks_the_label_is_refused(tmp_path):
    src = tmp_path / "raw"
    _raw(src, stem="bace",
         extra={"pIC50": [4.0 + i * 0.1 for i in range(len(SMILES))]})
    done = _run("--source-root", src, "--out-root", tmp_path / "out", "--label", "pIC50")
    assert done.returncode == 1
    combined = done.stdout + done.stderr
    assert "pIC50" in combined and "finer scale" in combined


def test_the_multi_task_error_names_the_binary_endpoints(tmp_path):
    src = tmp_path / "raw"
    _raw(src, stem="clintox", extra={
        "FDA_APPROVED": [i % 2 for i in range(len(SMILES))],
        "CT_TOX": [(i + 1) % 2 for i in range(len(SMILES))],
        "continuous": [float(i) for i in range(len(SMILES))],
    })
    done = _run("--source-root", src, "--out-root", tmp_path / "out")
    assert done.returncode == 1
    combined = done.stdout + done.stderr
    assert "FDA_APPROVED" in combined and "CT_TOX" in combined
    # The continuous column is not a binary endpoint, so it is not suggested as one.
    assert "'continuous'" not in combined


def test_list_endpoints_surveys_a_table_without_an_out_root(tmp_path):
    # The headless path: on a cluster the survey notebook is not available, and asking
    # which endpoints a table offers must not require naming a place to put datasets.
    src = tmp_path / "raw"
    _raw(src, stem="tox21", extra={
        "NR-AR": [i % 2 for i in range(len(SMILES))],
        "SR-ARE": [0] * (len(SMILES) - 1) + [1],      # minority 1: below the floor
        "continuous": [float(i) for i in range(len(SMILES))],
    })
    done = _run("--source-root", src, "--tasks", "tox21", "--list-endpoints")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "NR-AR" in done.stdout and "SR-ARE" in done.stdout
    assert "usable endpoint" in done.stdout
    # Nothing was written: no dataset directory, no inventory.
    assert not any(p.is_dir() for p in tmp_path.iterdir() if p.name != "raw")


def test_list_endpoints_marks_the_floor_and_the_leak(tmp_path):
    src = tmp_path / "raw"
    _raw(src, stem="bace", extra={"pIC50": [4.0 + i * 0.1 for i in range(len(SMILES))]})
    done = _run("--source-root", src, "--tasks", "bace", "--list-endpoints",
                "--min-minority", "5")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "LEAKS THE LABEL" in done.stdout, "pIC50 must be flagged, not offered"
    assert "1 usable endpoint" in done.stdout


def test_out_root_is_required_without_list_endpoints(tmp_path):
    src = tmp_path / "raw"
    _raw(src)
    done = _run("--source-root", src)
    assert done.returncode != 0
    assert "--out-root is required" in done.stdout + done.stderr


def test_a_task_below_the_minority_floor_is_skipped_loudly(tmp_path):
    src = tmp_path / "raw"
    _raw(src, labels=[1] + [0] * (len(SMILES) - 1))
    done = _run("--source-root", src, "--out-root", tmp_path / "out", "--min-minority", "5")
    assert done.returncode == 1
    assert "minority" in (done.stdout + done.stderr)


def test_refuses_to_write_inside_the_source_tree(tmp_path):
    src = tmp_path / "raw"
    _raw(src)
    done = _run("--source-root", src, "--out-root", src / "datasets")
    assert done.returncode != 0
    assert "refusing to write inside the source tree" in (done.stdout + done.stderr)
