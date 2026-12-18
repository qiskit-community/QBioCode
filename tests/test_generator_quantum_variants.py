"""generate_pilot_configs.py: qpl, --quantum-space, --measurement, --qpl-heads, noclassical.

Each test pins a failure that occurred while building these options, not a line of code:

* A fixed measurement given only as a one-value search list was NOT fixed: the tuner
  enqueues the default config as trial 0 and, finding the default outside the choices,
  adds it back -- so an "rdm2" run scored rdm1 trials and on a short budget reported
  rdm1 as the winner. It must also be the arm's default.
* Nothing configured must mean nothing written, so existing configs (and the embedding
  caches keyed on them) stay byte-identical.
* The new flags must be refused outside manifest mode rather than silently ignored.
"""

import importlib.util
import pathlib

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
GEN = ROOT / "experiments" / "pilot10" / "generate_pilot_configs.py"


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location("gpc_qv", GEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse(block):
    return yaml.safe_load(block) or {}


class TestNothingConfiguredWritesNothing:
    def test_no_options_and_no_qpl_is_empty(self, gen):
        assert gen.quantum_variant_block(["pqk"]) == ""
        assert gen.quantum_variant_block(["qsvc"]) == ""
        assert gen.quantum_variant_block([]) == ""

    def test_a_non_projection_arm_gets_nothing_whatever_the_options(self, gen):
        assert gen.quantum_variant_block(["qsvc"], quantum_space="wide",
                                         measurement="rdm2") == ""


class TestFixedMeasurementIsTheDefaultToo:
    @pytest.mark.parametrize("arm", ["pqk", "qpl"])
    def test_it_is_in_both_the_search_and_the_arm_default(self, gen, arm):
        """The regression this suite exists for: trial 0 reads <arm>_args, so a fixed
        measurement absent from it is re-added to the search as the default."""
        y = _parse(gen.quantum_variant_block([arm], measurement="rdm2"))
        assert y[f"gridsearch_{arm}_args"]["measurement"] == ["rdm2"]
        assert y[f"{arm}_args"]["measurement"] == "rdm2"

    def test_rdm2_selects_the_statevector_projector(self, gen):
        y = _parse(gen.quantum_variant_block(["qpl"], measurement="rdm2_nn"))
        assert y["projection_backend"] == "statevector"

    def test_rdm1_leaves_the_projector_alone(self, gen):
        y = _parse(gen.quantum_variant_block(["qpl"], measurement="rdm1"))
        assert "projection_backend" not in y


class TestWideSpace:
    def test_the_wide_space_is_written_for_each_projection_arm(self, gen):
        y = _parse(gen.quantum_variant_block(["pqk", "qpl"], quantum_space="wide"))
        for arm in ("pqk", "qpl"):
            assert y[f"gridsearch_{arm}_args"] == gen.WIDE_QUANTUM_SPACE

    def test_bandwidth_never_passes_pi_and_keeps_the_legacy_value(self, gen):
        """Past pi the feature-map angles wrap, so a wider range only adds collisions;
        1.0 is what every earlier run used and must stay searchable."""
        bw = gen.WIDE_QUANTUM_SPACE["bandwidth"]
        assert max(bw) <= 3.1416 and 1.0 in bw

    def test_size(self, gen):
        size = 1
        for values in gen.WIDE_QUANTUM_SPACE.values():
            size *= len(values)
        assert size == 480


class TestQplHeads:
    def test_default_heads(self, gen):
        y = _parse(gen.quantum_variant_block(["qpl"]))
        assert y["qpl_args"]["classical_models"] == ["catboost", "tabpfn"]

    def test_custom_heads(self, gen):
        y = _parse(gen.quantum_variant_block(["qpl"], qpl_heads=["xgb"]))
        assert y["qpl_args"]["classical_models"] == ["xgb"]


class TestModelGroups:
    def test_noclassical_drops_the_classical_job(self, gen):
        assert [g for g, _, _ in gen.model_groups(["pqk", "qpl", "noclassical"])] \
            == ["pqk", "qpl"]

    def test_named_classical_arms_form_a_matched_baseline(self, gen):
        groups = {g: c for g, c, _ in gen.model_groups(["qpl", "catboost", "tabpfn"])}
        assert groups["classical"] == ["catboost", "tabpfn"]

    def test_noclassical_with_classical_arms_is_a_contradiction(self, gen):
        with pytest.raises(ValueError, match="contradicts"):
            gen.model_groups(["qpl", "catboost", "noclassical"])

    def test_without_noclassical_the_group_is_kept_whole(self, gen):
        """Unchanged behaviour: a run naming only quantum arms still gets all nine."""
        groups = {g: c for g, c, _ in gen.model_groups(["pqk"])}
        assert len(groups["classical"]) == 9


class TestRefusedOutsideManifestMode:
    @pytest.mark.parametrize("flag", [["--quantum-space", "wide"],
                                      ["--measurement", "rdm2"],
                                      ["--qpl-heads", "catboost"]])
    def test_flag(self, flag, tmp_path):
        import subprocess
        import sys
        out = subprocess.run([sys.executable, str(GEN), *flag, "--config-dir",
                              str(tmp_path)], capture_output=True, text=True)
        assert out.returncode != 0
        assert "only apply with --split-mode manifest" in out.stderr


class TestCostModelPricesQpl:
    """--wall auto priced jobs with a cost model that had no qpl entry and raised
    KeyError: "no calibration for arm 'qpl'" on the first qpl job -- missed locally
    because the end-to-end run used a fixed --wall."""

    @pytest.fixture(scope="class")
    def cm(self):
        spec = importlib.util.spec_from_file_location(
            "cm_qv", ROOT / "experiments" / "pilot10" / "cost_model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_qpl_has_a_price_above_pqk(self, cm):
        pqk = cm.manifest_job_hours("pqk", "sv", 8, 250, n_splits=15)
        qpl = cm.manifest_job_hours("qpl", "sv", 8, 250, n_splits=15)
        assert qpl > pqk > 0

    def test_qpl_is_always_reported_as_extrapolated(self, cm):
        """No qpl job has been timed, so its wall must not look calibrated."""
        assert cm.manifest_extrapolated("sv", 8, 150, group="qpl")
        assert not cm.manifest_extrapolated("sv", 8, 150, group="pqk")

    def test_wide_space_and_rdm2_raise_the_projection_price(self, cm):
        base = cm.manifest_job_hours("pqk", "sv", 8, 250)
        wide = cm.manifest_job_hours("pqk", "sv", 8, 250, quantum_space="wide")
        rdm2 = cm.manifest_job_hours("pqk", "sv", 8, 250, quantum_space="wide",
                                     measurement="rdm2")
        assert base < wide < rdm2

    def test_the_factor_leaves_other_arms_alone(self, cm):
        for group in ("qsvc", "classical"):
            assert (cm.manifest_job_hours(group, "sv", 8, 250)
                    == cm.manifest_job_hours(group, "sv", 8, 250, quantum_space="wide",
                                             measurement="rdm2"))


class TestGeneratedJobsLoadThroughOmegaConf:
    """A second gridsearch_pqk_args is legal YAML, and yaml.safe_load accepted it -- but
    qprofiler loads configs through OmegaConf, which REFUSES a duplicate key. The block
    was appended after the template's own entry, so every pqk job was unloadable and the
    cluster's cache check failed on the first one. qpl escaped only because the template
    defines no qpl keys, which is why an end-to-end run of a qpl job did not catch it."""

    def test_drop_removes_a_multiline_flow_mapping(self, gen):
        body = ("a: 1\n"
                "gridsearch_pqk_args: {'encoding': ['Z'],\n"
                "                      'reps': [1]\n"
                "                      }\n"
                "# kept\n"
                "b: 2\n")
        out, n = gen._drop_top_level_key(body, "gridsearch_pqk_args")
        assert n == 1 and out == "a: 1\n# kept\nb: 2\n"

    @pytest.fixture(scope="class")
    def generated(self, tmp_path_factory):
        """Real jobs, through the real generator, over a tiny curated dataset + manifest."""
        import subprocess
        import sys

        import numpy as np
        import pandas as pd

        root = tmp_path_factory.mktemp("qv")
        ds = root / "datasets" / "pmlb__toy"
        ds.mkdir(parents=True)
        rng = np.random.default_rng(0)
        X = rng.normal(size=(60, 6))
        y = (X[:, 0] > 0).astype(int)
        frame = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
        frame["label"] = y
        frame.to_csv(ds / "pmlb__toy.csv", index=False)
        import hashlib
        sha = hashlib.sha256((ds / "pmlb__toy.csv").read_bytes()).hexdigest()
        m = int(np.bincount(y).min())
        (ds / "meta.yaml").write_text(yaml.safe_dump({
            "dataset_id": "pmlb__toy", "source": "pmlb", "n": 60, "p": 6,
            "minority_n": m, "minority_fraction": m / 60, "n_components_max": 6,
            "group_col": None, "family": "real_tabular", "sha256": sha,
            "class_counts": {0: int((y == 0).sum()), 1: int((y == 1).sum())}}))
        splits = root / "splits"
        subprocess.run([sys.executable, str(ROOT / "benchmark" / "make_splits.py"),
                        "--datasets", str(root / "datasets"), "--out", str(splits)],
                       check=True, capture_output=True)
        out = {}
        for measurement in ("rdm1", "rdm2"):
            run = root / "runs"
            rid = f"t-{measurement}"
            subprocess.run([sys.executable, str(GEN), "--split-mode", "manifest",
                            "--datasets-root", str(root / "datasets"), "--split-dir",
                            str(splits), "--runs-dir", str(run), "--run-id", rid,
                            "--datasets", "pmlb__toy", "--splits", "1", "--n-trials", "3",
                            "--models", "pqk,qpl,noclassical", "--quantum-space", "wide",
                            "--measurement", measurement, "--embedding-cache", "",
                            "--embed-above", "13", "--wall", "1:00"],
                           check=True, capture_output=True)
            out[measurement] = sorted((run / rid / "pmlb__toy").glob("*.yaml"))
        return out

    @pytest.mark.parametrize("measurement", ["rdm1", "rdm2"])
    def test_every_generated_job_loads_through_omegaconf(self, gen, generated, measurement):
        from omegaconf import OmegaConf

        jobs = generated[measurement]
        assert {p.name.rsplit("_", 1)[1] for p in jobs} == {"pqk.yaml", "qpl.yaml"}
        for path in jobs:
            text = path.read_text()
            keys = gen._top_level_keys(text)
            assert sorted({k for k in keys if keys.count(k) > 1}) == [], path.name
            cfg = OmegaConf.load(path)                 # what qprofiler does
            arm = cfg.quantum_model[0]
            assert cfg[f"gridsearch_{arm}_args"]["measurement"] == [measurement]
            assert cfg[f"{arm}_args"]["measurement"] == measurement


class TestStatusCountsQplHeads:
    """qpl writes one result row PER HEAD, but status counted it as one row per split, so
    a qpl job that wrote only its first head -- and died before tabpfn -- read as done.
    collate_results imports read_config from status, so the same count decided
    'complete' there too."""

    @pytest.fixture(scope="class")
    def status(self):
        import sys
        sys.path.insert(0, str(ROOT / "experiments" / "pilot10"))
        import status as module
        return module

    @staticmethod
    def _job(tmp_path, quantum, qpl_heads=None, splits=3):
        lines = ["split_mode: manifest", f"splits: [{', '.join(str(i) for i in range(1, splits + 1))}]",
                 "embeddings: ['none']", "classical_model: []", f"quantum_model: {quantum}"]
        if qpl_heads is not None:
            lines += ["qpl_args: {'encoding': ZZ, 'reps': 4,",
                      f"           'classical_models': {qpl_heads}}}"]
        path = tmp_path / "ds" / "job.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        return path

    @pytest.mark.parametrize("heads, expected", [(["catboost", "tabpfn"], 6),
                                                 (["catboost", "lr", "xgb"], 9),
                                                 (["catboost"], 3)])
    def test_qpl_expects_one_row_per_head_per_split(self, status, tmp_path, heads, expected):
        cfg = status.read_config(self._job(tmp_path, ["qpl"], heads))
        assert cfg["expected"] == expected

    def test_pqk_is_unchanged(self, status, tmp_path):
        assert status.read_config(self._job(tmp_path, ["pqk"]))["expected"] == 3

    def test_qpl_without_heads_uses_compute_qpls_default(self, status, tmp_path):
        cfg = status.read_config(self._job(tmp_path, ["qpl"]))
        assert cfg["expected"] == 3 * len(status.QPL_DEFAULT_HEADS)


class TestTabpfnLeftOutWhenTheProjectionIsTooWide:
    """openml__ilpd (11 features, unembedded) at rdm2 projects to 3*11 + 9*55 = 528
    columns; TabPFN v2 refuses more than 500, so every tuning trial raised and the job
    ended "every tuning trial failed". compute_qpl now drops the head, but a YAML still
    naming it makes status.py expect a row the job never writes -- partial for ever. The
    generator must leave the head out, so YAML, rows and count agree."""

    @pytest.mark.parametrize("qubits, measurement, width", [
        (11, "rdm2", 528), (10, "rdm2", 435), (11, "rdm2_nn", 123), (11, "rdm1", 33)])
    def test_width(self, gen, qubits, measurement, width):
        assert gen.projection_width(qubits, measurement) == width

    def test_ilpd_rdm2_is_catboost_only(self, gen):
        y = _parse(gen.quantum_variant_block(["qpl"], measurement="rdm2", qubits=11))
        assert y["qpl_args"]["classical_models"] == ["catboost"]

    @pytest.mark.parametrize("qubits, measurement", [(10, "rdm2"), (11, "rdm2_nn"),
                                                     (11, "rdm1"), (None, "rdm2")])
    def test_tabpfn_kept_when_it_fits_or_width_unknown(self, gen, qubits, measurement):
        y = _parse(gen.quantum_variant_block(["qpl"], measurement=measurement, qubits=qubits))
        assert y["qpl_args"]["classical_models"] == ["catboost", "tabpfn"]

    def test_tabpfn_as_the_only_head_is_refused(self, gen):
        with pytest.raises(ValueError, match="no head can run"):
            gen.quantum_variant_block(["qpl"], measurement="rdm2", qubits=11,
                                      qpl_heads=["tabpfn"])


class TestAerMpsProjection:
    """--projection-backend aer_mps, for the 24-qubit Region A run. Two failures it pins:
    'full' entanglement left in an MPS search (an MPS cannot compress it -- a trial that
    draws it kills the job), and a job still on backend 'mps_simulator', which
    compute_pqk refuses alongside a local projector, so every trial failed."""

    def test_the_backend_is_written_for_every_measurement(self, gen):
        for m in (None, "rdm1", "rdm2_nn", "rdm2"):
            y = _parse(gen.quantum_variant_block(["pqk"], measurement=m,
                                                 projection_backend="aer_mps"))
            assert y["projection_backend"] == "aer_mps"
            assert y["backend"] == "statevector_simulator"

    def test_full_is_out_of_the_mps_search(self, gen):
        y = _parse(gen.quantum_variant_block(["pqk", "qpl"], quantum_space="wide",
                                             projection_backend="aer_mps"))
        for arm in ("pqk", "qpl"):
            ent = y[f"gridsearch_{arm}_args"]["entanglement"]
            assert "full" not in ent and {"linear", "pairwise", "circular"} <= set(ent)

    def test_without_it_nothing_changes(self, gen):
        """The 8-qubit runs: rdm2 on the statevector, rdm1 on the estimator path."""
        assert _parse(gen.quantum_variant_block(["pqk"], measurement="rdm2"))[
            "projection_backend"] == "statevector"
        assert "projection_backend" not in _parse(
            gen.quantum_variant_block(["pqk"], measurement="rdm1"))
        assert "full" in _parse(gen.quantum_variant_block(["pqk"], quantum_space="wide"))[
            "gridsearch_pqk_args"]["entanglement"]


class TestEntanglementRestriction:
    """--entanglement, for the 48-qubit histology run. 'circular' on MPS wraps a gate from
    the last qubit to the first; at 48 qubits ~10% of P/ZZ-circular trials ran past 3 h and
    2.3% of all trials took 68% of the QPL hours. The failures it pins: the list leaving
    the arms' default (trial 0) outside the space, which the tuner silently adds back; a
    value the space never had (e.g. 'full' on MPS) accepted; and the option changing
    anything when it is not given."""

    def test_it_restricts_both_projection_arms(self, gen):
        y = _parse(gen.quantum_variant_block(["pqk", "qpl"], quantum_space="wide",
                                             projection_backend="aer_mps",
                                             entanglement=["linear", "pairwise"]))
        for arm in ("pqk", "qpl"):
            assert y[f"gridsearch_{arm}_args"]["entanglement"] == ["linear", "pairwise"]
        assert y["qpl_args"]["entanglement"] == "pairwise"   # trial 0 stays inside

    def test_the_space_order_is_kept(self, gen):
        y = _parse(gen.quantum_variant_block(["qpl"], quantum_space="wide",
                                             projection_backend="aer_mps",
                                             entanglement=["pairwise", "linear"]))
        assert y["gridsearch_qpl_args"]["entanglement"] == ["linear", "pairwise"]

    def test_dropping_the_default_is_refused(self, gen):
        with pytest.raises(ValueError, match="must keep 'pairwise'"):
            gen.quantum_variant_block(["qpl"], quantum_space="wide",
                                      projection_backend="aer_mps", entanglement=["linear"])

    def test_a_value_outside_the_space_is_refused(self, gen):
        with pytest.raises(ValueError, match="non-empty subset"):
            gen.quantum_variant_block(["qpl"], quantum_space="wide",
                                      projection_backend="aer_mps",
                                      entanglement=["pairwise", "full"])

    def test_it_is_refused_on_the_fourier_backend(self, gen):
        with pytest.raises(ValueError, match="no meaning on the 'fourier' backend"):
            gen.quantum_variant_block(["qpl"], projection_backend="fourier",
                                      entanglement=["linear", "pairwise"])

    def test_it_alone_is_enough_to_write_a_block(self, gen):
        y = _parse(gen.quantum_variant_block(["pqk"], entanglement=["linear", "pairwise"]))
        assert y["gridsearch_pqk_args"]["entanglement"] == ["linear", "pairwise"]

    def test_without_it_nothing_changes(self, gen):
        kw = dict(quantum_space="wide", projection_backend="aer_mps", measurement="rdm1")
        assert (gen.quantum_variant_block(["pqk", "qpl"], **kw)
                == gen.quantum_variant_block(["pqk", "qpl"], entanglement=None, **kw))
        assert gen.quantum_variant_block(["pqk"]) == ""

    def test_it_is_refused_outside_manifest_mode(self, tmp_path):
        import subprocess
        import sys
        out = subprocess.run([sys.executable, str(GEN), "--entanglement", "linear,pairwise",
                              "--config-dir", str(tmp_path)], capture_output=True, text=True)
        assert out.returncode != 0 and "only apply with --split-mode manifest" in out.stderr


class TestWideEmbedding:
    """--n-components 24 --embed-above 23 --min-features 14, through the real generator."""

    @pytest.fixture(scope="class")
    def run(self, tmp_path_factory):
        import hashlib
        import subprocess
        import sys

        import numpy as np
        import pandas as pd

        root = tmp_path_factory.mktemp("d24")
        rng = np.random.default_rng(0)
        for name, p in (("pmlb__w30", 30), ("pmlb__w18", 18), ("pmlb__w8", 8)):
            d = root / "datasets" / name
            d.mkdir(parents=True)
            X = rng.normal(size=(60, p))
            y = (X[:, 0] > 0).astype(int)
            f = pd.DataFrame(X, columns=[f"f{i}" for i in range(p)])
            f["label"] = y
            f.to_csv(d / f"{name}.csv", index=False)
            m = int(np.bincount(y).min())
            (d / "meta.yaml").write_text(yaml.safe_dump({
                "dataset_id": name, "source": "pmlb", "n": 60, "p": p, "minority_n": m,
                "minority_fraction": m / 60, "n_components_max": p, "group_col": None,
                "family": "real_tabular",
                "sha256": hashlib.sha256((d / f"{name}.csv").read_bytes()).hexdigest(),
                "class_counts": {0: int((y == 0).sum()), 1: int((y == 1).sum())}}))
        subprocess.run([sys.executable, str(ROOT / "benchmark" / "make_splits.py"),
                        "--datasets", str(root / "datasets"), "--out", str(root / "splits")],
                       check=True, capture_output=True)

        def generate(*extra):
            return subprocess.run(
                [sys.executable, str(GEN), "--split-mode", "manifest", "--datasets-root",
                 str(root / "datasets"), "--split-dir", str(root / "splits"), "--runs-dir",
                 str(root / "runs"), "--datasets", "pmlb__w30,pmlb__w18,pmlb__w8",
                 "--splits", "1", "--n-trials", "3", "--models", "pqk,qpl,catboost,tabpfn",
                 "--embedding-cache", "", "--wall", "1:00", *extra],
                capture_output=True, text=True)

        out = generate("--run-id", "d24", "--n-components", "24", "--embed-above", "23",
                       "--min-features", "14", "--quantum-space", "wide", "--measurement",
                       "rdm2_nn", "--projection-backend", "aer_mps")
        assert out.returncode == 0, out.stderr
        return root, out, generate

    def test_bands(self, run):
        root, out, _ = run
        assert "skipping pmlb__w8: 8 features, below --min-features 14" in out.stdout
        jobs = {p.name: p for p in (root / "runs" / "d24").glob("*/*.yaml")}
        from omegaconf import OmegaConf
        w30 = OmegaConf.load(jobs["pmlb__w30_pca_i01_pqk.yaml"])
        assert w30.n_components == 24 and list(w30.embeddings) == ["pca"]
        assert w30.projection_backend == "aer_mps" and w30.backend == "statevector_simulator"
        w18 = OmegaConf.load(jobs["pmlb__w18_none_i01_qpl.yaml"])
        assert list(w18.embeddings) == ["none"]
        # rdm2_nn at 18 qubits is 3*18 + 9*17 = 207 columns: TabPFN stays.
        assert list(w18.qpl_args.classical_models) == ["catboost", "tabpfn"]
        cls = OmegaConf.load(jobs["pmlb__w30_pca_i01_classical.yaml"])
        assert list(cls.classical_model) == ["catboost", "tabpfn"] and not cls.quantum_model

    def test_an_embedding_wider_than_the_narrowest_embedded_dataset_is_refused(self, run):
        _, _, generate = run
        out = generate("--run-id", "bad", "--n-components", "24", "--embed-above", "13")
        assert out.returncode != 0 and "--embed-above must be at least 23" in out.stderr

    def test_n_components_is_refused_outside_manifest_mode(self, tmp_path):
        import subprocess
        import sys
        out = subprocess.run([sys.executable, str(GEN), "--n-components", "24",
                              "--config-dir", str(tmp_path)], capture_output=True, text=True)
        assert out.returncode != 0 and "only apply with --split-mode manifest" in out.stderr

    def test_embeddings_pca_drops_umap_and_leaves_raw_width_alone(self, run):
        """--embeddings pca: without it a PCA-only plan leaves UMAP configs on disk that
        status.py counts as 'todo' for ever. A dataset at raw width must keep its job."""
        root, _, generate = run
        out = generate("--run-id", "pcaonly", "--n-components", "24", "--embed-above", "23",
                       "--embeddings", "pca")
        assert out.returncode == 0, out.stderr
        names = {p.name for p in (root / "runs" / "pcaonly").glob("*/*.yaml")}
        assert "pmlb__w30_pca_i01_qpl.yaml" in names
        assert not any("_umap_" in n for n in names)
        assert "pmlb__w18_none_i01_qpl.yaml" in names

    def test_embeddings_names_only_pca_or_umap(self, run):
        _, _, generate = run
        out = generate("--run-id", "bademb", "--n-components", "24", "--embed-above", "23",
                       "--embeddings", "tsne")
        assert out.returncode != 0 and "name pca, umap or both" in out.stderr


class TestHeisenbergSpace:
    """--quantum-space heisenberg: the Hamiltonian-evolution embedding on n + 1 qubits.

    Trial 0 must lie inside the space (a default outside the choices is ADDED to them, see
    TestFixedMeasurementIsTheDefaultToo), the whole space must fit the 30-trial budget so
    every configuration is tried, and the in-fold input rescale must reach the arm."""

    def _block(self, gen, arms=("qpl",), **kw):
        kw.setdefault("projection_backend", "aer_mps")
        kw.setdefault("measurement", "rdm1")
        return _parse(gen.quantum_variant_block(list(arms), quantum_space="heisenberg", **kw))

    def test_the_space_and_its_default(self, gen):
        cfg = self._block(gen)
        space = cfg["gridsearch_qpl_args"]
        assert space["encoding"] == ["heisenberg"] and space["entanglement"] == ["linear"]
        assert space["reps"] == [1, 3, 5]
        assert space["bandwidth"] == [2.0 ** k for k in range(-6, 2)]
        assert len(space["reps"]) * len(space["bandwidth"]) == 24      # <= 30: all tried
        default = cfg["qpl_args"]
        assert default["encoding"] == "heisenberg" and default["entanglement"] == "linear"
        assert default["reps"] in space["reps"]
        assert default.get("bandwidth", 1.0) in space["bandwidth"]
        assert default["input_range"] == pytest.approx([-1.5707963267948966,
                                                        1.5707963267948966])
        assert cfg["projection_backend"] == "aer_mps"

    def test_pqk_gets_the_same_default(self, gen):
        cfg = self._block(gen, arms=("pqk",))
        assert cfg["pqk_args"]["encoding"] == "heisenberg"
        assert cfg["pqk_args"]["reps"] == 5
        assert cfg["pqk_args"]["input_range"] == pytest.approx([-1.5707963267948966,
                                                                1.5707963267948966])

    @pytest.mark.parametrize("backend", [None, "fourier"])
    def test_it_needs_a_local_quantum_projector(self, gen, backend):
        with pytest.raises(ValueError, match="n \\+ 1 qubits"):
            gen.quantum_variant_block(["qpl"], quantum_space="heisenberg",
                                      projection_backend=backend)

    def test_entanglement_is_refused(self, gen):
        with pytest.raises(ValueError, match="no meaning for --quantum-space heisenberg"):
            gen.quantum_variant_block(["qpl"], quantum_space="heisenberg",
                                      projection_backend="aer_mps",
                                      entanglement=["linear", "pairwise"])

    def test_the_width_counts_the_extra_qubit(self, gen):
        assert gen.projection_width(48, "rdm1", "heisenberg") == 147
        assert gen.projection_width(48, "rdm1") == 144
        cfg = self._block(gen, qubits=48)
        assert cfg["qpl_args"]["classical_models"] == ["catboost", "tabpfn"]
        # rdm2_nn on 49 qubits is 3*49 + 9*48 = 579 > 500: tabpfn left out.
        cfg = self._block(gen, qubits=48, measurement="rdm2_nn")
        assert cfg["qpl_args"]["classical_models"] == ["catboost"]

    def test_the_block_loads_through_omegaconf(self, gen):
        from omegaconf import OmegaConf

        text = gen.quantum_variant_block(["qpl"], quantum_space="heisenberg",
                                         projection_backend="aer_mps", measurement="rdm1")
        cfg = OmegaConf.create(text)
        assert list(cfg.qpl_args.input_range) == pytest.approx([-1.5707963267948966,
                                                                1.5707963267948966])
        assert cfg.qpl_args.encoding == "heisenberg"


class TestInputRange:
    """--input-range LO,HI: the Pauli-map arms rescale their inputs in-fold to [LO, HI].

    It must reach BOTH arms' defaults (pqk_args and qpl_args: fold_fixed carries an
    unsearched <arm>_args key into every trial and the refit), stay out of the search
    space, and leave a run without the flag byte-identical."""

    def test_written_into_both_defaults_not_the_space(self, gen):
        cfg = _parse(gen.quantum_variant_block(["pqk", "qpl"], quantum_space="wide",
                                               measurement="rdm1", input_range=(0, 1)))
        assert cfg["qpl_args"]["input_range"] == [0.0, 1.0]
        assert cfg["pqk_args"]["input_range"] == [0.0, 1.0]
        assert cfg["qpl_args"]["encoding"] == "ZZ" and cfg["qpl_args"]["reps"] == 4
        for arm in ("pqk", "qpl"):
            assert "input_range" not in cfg[f"gridsearch_{arm}_args"]
        assert cfg["gridsearch_qpl_args"] == _parse(gen.quantum_variant_block(
            ["qpl"], quantum_space="wide", measurement="rdm1"))["gridsearch_qpl_args"]

    def test_alone_it_does_not_rewrite_the_search(self, gen):
        # A default-space pqk job keeps the template's search (continuous log bandwidth),
        # not DEFAULT_PROJECTION_SPACE's grid: build_manifest_job adds the key instead.
        assert gen.quantum_variant_block(["pqk"], input_range=(0, 1)) == ""

    def test_without_the_flag_nothing_changes(self, gen):
        assert gen.quantum_variant_block(["pqk"]) == ""
        a = gen.quantum_variant_block(["pqk", "qpl"], quantum_space="wide", measurement="rdm1")
        b = gen.quantum_variant_block(["pqk", "qpl"], quantum_space="wide", measurement="rdm1",
                                      input_range=None)
        assert a == b and "input_range" not in a

    def test_refused_for_heisenberg(self, gen):
        with pytest.raises(ValueError, match="does not apply to --quantum-space heisenberg"):
            gen.quantum_variant_block(["qpl"], quantum_space="heisenberg",
                                      projection_backend="aer_mps", input_range=(0, 1))

    @pytest.mark.parametrize("text, expected", [("0,1", (0.0, 1.0)), (" -1 , 1 ", (-1.0, 1.0)),
                                                (None, None)])
    def test_parse(self, gen, text, expected):
        assert gen.parse_input_range(text) == expected

    @pytest.mark.parametrize("text", ["1,0", "0", "0,1,2", "a,b", "0,inf", "1,1"])
    def test_parse_refuses(self, gen, text):
        with pytest.raises(ValueError, match="--input-range"):
            gen.parse_input_range(text)

    def test_the_block_loads_through_omegaconf(self, gen):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(gen.quantum_variant_block(
            ["pqk", "qpl"], quantum_space="wide", measurement="rdm1", input_range=(0, 1)))
        assert list(cfg.qpl_args.input_range) == [0.0, 1.0]
        assert list(cfg.pqk_args.input_range) == [0.0, 1.0]


class TestTemplateInputRange:
    """--input-range reaches qsvc (not a projection arm) and a default-space pqk job (whose
    search the block leaves alone) through the template's own <arm>_args: the template's
    other values are kept, and the job still loads."""

    TEMPLATE = ("x: 1\nqsvc_args: {'C': 0.01,\n            'pegasos': False,\n"
                "            'encoding': ZZ,\n            'reps': 2,\n            }\ny: 2\n")

    def test_added_and_the_rest_kept(self, gen):
        out = gen._template_input_range(self.TEMPLATE, "qsvc", (0, 1))
        cfg = yaml.safe_load(out)
        assert cfg["qsvc_args"]["input_range"] == [0.0, 1.0]
        assert cfg["qsvc_args"]["C"] == 0.01 and cfg["qsvc_args"]["reps"] == 2
        assert cfg["x"] == 1 and cfg["y"] == 2
        from omegaconf import OmegaConf
        assert list(OmegaConf.create(out).qsvc_args.input_range) == [0.0, 1.0]

    def test_refused_when_the_template_has_no_single_mapping(self, gen):
        with pytest.raises(ValueError, match="qsvc_args"):
            gen._template_input_range("x: 1\n", "qsvc", (0, 1))

    @staticmethod
    def _job(gen, tmp_path, group, quantum, **kw):
        ds = {"id": "toy", "folder": str(tmp_path / "toy"), "csv": "toy.csv",
              "rows": 200, "feats": 40}
        _, body = gen.build_manifest_job(
            1, 1, ds, "pca", group, [], quantum, 1, 0, 0, run_root=str(tmp_path / "runs"),
            run_id="r", split_dir=str(tmp_path / "splits"), n_trials=30, qnn_readout="tune",
            embedding_cache=str(tmp_path / "emb"), why="test", **kw)
        return body

    @pytest.mark.parametrize("arm", ["pqk", "qsvc"])
    def test_default_space_job_differs_only_by_the_key(self, gen, tmp_path, arm):
        from omegaconf import OmegaConf

        plain = yaml.safe_load(self._job(gen, tmp_path, arm, [arm]))
        text = self._job(gen, tmp_path, arm, [arm], input_range=(0, 1))
        scaled = yaml.safe_load(text)
        assert scaled[f"{arm}_args"].pop("input_range") == [0.0, 1.0]
        assert scaled == plain                      # the search space included
        assert isinstance(plain[f"gridsearch_{arm}_args"]["bandwidth"], dict)
        assert list(OmegaConf.create(text)[f"{arm}_args"].input_range) == [0.0, 1.0]

    def test_a_block_job_carries_it_once(self, gen, tmp_path):
        text = self._job(gen, tmp_path, "pqk", ["pqk"], quantum_space="wide",
                         measurement="rdm1", input_range=(0, 1))
        assert text.count("\npqk_args: {") == 1
        assert yaml.safe_load(text)["pqk_args"]["input_range"] == [0.0, 1.0]
