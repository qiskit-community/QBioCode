"""curate_tcga.py --assay methylation, and that the RNA path did not move.

The RNA corpus is pinned by sha256 in every split manifest and job, so the RNA path is
checked byte for byte against the previous version of the script, not just for shape.
Methylation is checked for what differs from RNA: probe ids in either orientation,
labels joined per PATIENT from a patient-level table (TCGA-CDR style) -- a corpus of its
own, so a patient needs no RNA sample -- missing probes dropped rather than imputed, and
ids and a cluster that cannot be confused with the RNA cohorts.
"""

import gzip
import importlib.util
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "benchmark" / "curate_tcga.py"


def _patients(n, cancer="BRCA"):
    return [f"TCGA-{cancer[:2]}-{i:04d}" for i in range(n)]


def _labels(tmp, patients, cancer="BRCA", seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, len(patients))
    y[:6], y[6:12] = 0, 1
    rows = [{"cancer_type": cancer, "sample_barcode": f"{p}-01A", "patient_barcode": p,
             "PFI_label": int(v), "OS_label": int(v), "split": s}
            for p, v in zip(patients, y) for s in range(2)]   # 2 split rows per sample
    (tmp / "splits").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(tmp / "splits" / "split_assignments.csv", index=False)
    return dict(zip(patients, y))


def _run(*args, script=SCRIPT):
    return subprocess.run([sys.executable, str(script), *map(str, args)],
                          capture_output=True, text=True)


def test_rna_output_is_byte_identical_to_the_previous_script(tmp_path):
    pytest.importorskip("pyarrow", reason="the RNA matrices are parquet")
    previous = pathlib.Path("/tmp/curate_tcga_HEAD.py")
    if not previous.exists():
        pytest.skip("previous version not exported (git show HEAD:benchmark/curate_tcga.py)")
    src = tmp_path / "processed"
    patients = _patients(40)
    _labels(src, patients)
    rng = np.random.default_rng(1)
    genes = [f"ENSG{i:011d}" for i in range(30)]
    m = pd.DataFrame(rng.normal(size=(30, 40)), index=genes,
                     columns=[f"{p}-01A" for p in patients])
    (src / "matrices").mkdir()
    m.to_parquet(src / "matrices" / "rna_log2tpm_protein_coding_rescaled_BRCA.parquet")
    a, b = _run("--source-root", src, "--out-root", tmp_path / "new" / "ds"), \
        _run("--source-root", src, "--out-root", tmp_path / "old" / "ds", script=previous)
    assert a.returncode == 0 and b.returncode == 0, (a.stderr, b.stderr)
    for rel in ("ds/tcga__BRCA/tcga__BRCA.csv", "ds/tcga__BRCA/meta.yaml"):
        old = (tmp_path / "old" / rel).read_text().replace(str(tmp_path / "old"), "X")
        new = (tmp_path / "new" / rel).read_text().replace(str(tmp_path / "new"), "X")
        assert old == new, rel


def _cdr(path, patients, cancer="BRCA", seed=0):
    """A TCGA-CDR-style patient table: bcr_patient_barcode, type, PFI (+ a NaN row)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, len(patients))
    y[:6], y[6:12] = 0, 1
    rows = [{"bcr_patient_barcode": p, "type": cancer, "PFI": int(v), "OS": int(v)}
            for p, v in zip(patients, y)]
    rows.append({"bcr_patient_barcode": "TCGA-BR-7777", "type": cancer, "PFI": None,
                 "OS": 1})                                   # unlabelled patient
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return dict(zip(patients, y))


CDR_ARGS = ("--labels-patient-col", "bcr_patient_barcode", "--labels-cancer-col", "type",
            "--label", "PFI")


@pytest.fixture
def methylation(tmp_path):
    """Probes x aliquot barcodes, tsv.gz, with the cases that differ from RNA."""
    src = tmp_path / "meth"
    patients = _patients(40)
    y = _cdr(src / "cdr.csv", patients)
    rng = np.random.default_rng(2)
    cols, truth = [], {}
    for i, p in enumerate(patients):
        cols.append(f"{p}-01A-11D-A10A-05")                  # primary tumour aliquot
        if i == 0:
            cols.append(f"{p}-01B-21D-A10B-05")              # a second vial, same type
        if i == 1:
            cols.append(f"{p}-11A-11D-A10A-05")              # normal tissue: dropped
    cols.append("TCGA-BR-9999-01A-11D-A10A-05")              # patient not in the table
    cols.append("TCGA-BR-7777-01A-11D-A10A-05")              # patient with PFI missing
    probes = [f"cg{i:08d}" for i in range(25)] + ["ch.1.1234", "rs10796216"]
    beta = pd.DataFrame(rng.uniform(0, 1, (len(probes), len(cols))), index=probes,
                        columns=cols)
    beta.iloc[3, 5] = np.nan                                 # one missing value
    beta.iloc[7, :] = np.nan                                 # a probe missing everywhere
    (src / "matrices").mkdir()
    with gzip.open(src / "matrices" / "TCGA_methylation450_BRCA.tsv.gz", "wt") as fh:
        beta.to_csv(fh, sep="\t")
    return src, beta, y


def test_methylation_curates(methylation, tmp_path):
    src, beta, y = methylation
    out = tmp_path / "data" / "datasets_tcgameth"
    r = _run("--assay", "methylation", "--source-root", src, "--labels", src / "cdr.csv",
             *CDR_ARGS, "--out-root", out, "--on-duplicate-patient", "average")
    assert r.returncode == 0, r.stdout + r.stderr
    d = out / "tcgameth__BRCA"
    data = pd.read_csv(d / "tcgameth__BRCA.csv")
    meta = yaml.safe_load((d / "meta.yaml").read_text())
    assert meta["family"] == "tcga_meth" and meta["label_join"] == "patient_barcode"
    assert meta["source"] == "tcgameth" and meta["dataset_id"] == "tcgameth__BRCA"
    assert meta["n"] == 40                      # one row per labelled patient
    assert meta["samples_without_label"] == 2   # TCGA-BR-9999 (absent), -7777 (NaN PFI)
    assert meta["label_col_original"] == "PFI"
    # probe 7 (all missing) and probe 3 (one missing) are dropped; nothing missing left
    assert meta["dropped_missing_probes"] == 2 and not data.isna().any().any()
    assert "rs10796216" in data.columns or meta["p"] == data.shape[1] - 1
    # the label is the patient's PFI from the RNA table
    assert sorted(data.label.value_counts().to_dict().items()) == \
        sorted(pd.Series(y).value_counts().to_dict().items())
    # replicate vials averaged, then rounded to 4 decimals
    probe = "cg00000000"
    p0 = beta.loc[probe, [c for c in beta.columns if c.startswith("TCGA-BR-0000-01")]].mean()
    assert round(p0, 4) in set(data[probe].round(4))
    assert (data.drop(columns="label").round(4) == data.drop(columns="label")).all().all()
    assert (out.parent / "inventory_tcgameth.csv").exists()
    assert not (out.parent / "inventory_tcga.csv").exists()   # the RNA inventory is untouched
    # and the corpus split builder accepts it
    s = subprocess.run([sys.executable, str(ROOT / "benchmark" / "make_splits.py"),
                        "--datasets", str(out), "--out", str(tmp_path / "splits")],
                       capture_output=True, text=True)
    assert s.returncode == 0, s.stderr
    assert (tmp_path / "splits" / "tcgameth__BRCA.json").exists()


def test_samples_by_probes_parquet_is_read_the_same(methylation, tmp_path):
    pytest.importorskip("pyarrow")
    src, beta, _ = methylation
    for f in (src / "matrices").iterdir():
        f.unlink()
    beta.T.to_parquet(src / "matrices" / "meth_BRCA.parquet")
    out = tmp_path / "o" / "ds"
    r = _run("--assay", "methylation", "--source-root", src, "--out-root", out,
             "--labels", src / "cdr.csv", *CDR_ARGS, "--on-duplicate-patient", "average")
    assert r.returncode == 0, r.stdout + r.stderr
    assert yaml.safe_load((out / "tcgameth__BRCA" / "meta.yaml").read_text())["n"] == 40


def test_a_gene_matrix_is_refused_as_methylation(tmp_path):
    src = tmp_path / "m"
    patients = _patients(20)
    _labels(src, patients)
    (src / "matrices").mkdir()
    pd.DataFrame(np.ones((5, 20)), index=[f"ENSG{i:011d}" for i in range(5)],
                 columns=[f"{p}-01A" for p in patients]).to_csv(
        src / "matrices" / "x_BRCA.csv")
    r = _run("--assay", "methylation", "--source-root", src, "--out-root", tmp_path / "o" / "d",
             "--labels", src / "splits" / "split_assignments.csv")
    assert r.returncode != 0 and "expected cg/ch. probe ids" in r.stdout


def test_patients_without_rna_are_kept(tmp_path):
    """Its own corpus: a methylation patient the RNA table never saw still gets its CDR
    label. Joined to the RNA split table instead, the same patient would be dropped."""
    src = tmp_path / "meth"
    patients = _patients(30)
    _cdr(src / "cdr.csv", patients)
    _labels(src, patients[:20])                    # an "RNA" table with only 20 of them
    rng = np.random.default_rng(3)
    (src / "matrices").mkdir()
    pd.DataFrame(rng.uniform(0, 1, (10, 30)), index=[f"cg{i:08d}" for i in range(10)],
                 columns=[f"{p}-01A-11D-A10A-05" for p in patients]).to_csv(
        src / "matrices" / "meth_BRCA.tsv", sep="\t")
    out = {}
    for name, labels, extra in (("cdr", src / "cdr.csv", CDR_ARGS),
                                ("rna", src / "splits" / "split_assignments.csv", ())):
        r = _run("--assay", "methylation", "--source-root", src, "--labels", labels, *extra,
                 "--out-root", tmp_path / name / "ds", "--min-minority", "2")
        assert r.returncode == 0, r.stdout + r.stderr
        out[name] = yaml.safe_load((tmp_path / name / "ds" / "tcgameth__BRCA" /
                                    "meta.yaml").read_text())["n"]
    assert out == {"cdr": 30, "rna": 20}


def test_labels_are_required_for_methylation(tmp_path):
    (tmp_path / "src").mkdir()
    r = _run("--assay", "methylation", "--source-root", tmp_path / "src",
             "--out-root", tmp_path / "out")
    assert r.returncode != 0 and "needs --labels" in r.stderr


def test_methylation_is_its_own_cluster():
    spec = importlib.util.spec_from_file_location(
        "mr", ROOT / "qbiocode" / "utils" / "meta_regression.py")
    mr = importlib.util.module_from_spec(spec)
    sys.modules["mr"] = mr
    spec.loader.exec_module(mr)
    assert mr.dataset_family("tcgameth__BRCA") == mr.dataset_family("tcgameth__LUAD") \
        == "tcgameth"
    assert mr.dataset_family("tcga__LUAD") == "tcga"
