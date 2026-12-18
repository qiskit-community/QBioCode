"""
Tests for the liability-threshold labels of the quantum data generators.

Every family can replace its ``1[F > median(F)]`` label with a liability-threshold label,
``y = 1[sqrt(h2) z + sqrt(1 - h2) e > t]`` with ``z`` the standardised target and ``e``
Gaussian noise, at a chosen prevalence, with the threshold set on the sample or on a
reference draw. The tests pin four properties, each of which a plausible bug would
break silently:

* **The default is untouched.** Passing the default knobs writes the same bytes as not
  passing them, and adds nothing to the metadata, so every shipped dataset still
  reproduces.
* **Noise moves labels, never features.** The noise has its own random stream, so the
  rungs of an ``h2`` ladder are paired: the same rows, the same features and the same
  target, with only the labels changed.
* **The written label is the recorded rule.** ``meta/<name>_label.npz`` and
  ``label_model`` reproduce every label, and the Bayes posterior they imply is the one
  the diagnostics were scored with.
* **A reference threshold is shared.** Seeds of one concept get one rule, which a
  sample median cannot give them.

Sizes follow ``test_quantum_data_generation.py``: four qubits and 16 rows, with small
reference draws.
"""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from conftest import ensure_package, load_module


def _load():
    """Load the generators by path under their real dotted names (see the sibling suite)."""
    ensure_package("qbiocode", "qbiocode")
    ensure_package("qbiocode.data_generation", "qbiocode/data_generation")
    names = ["quantum_core", "make_ground_state", "make_time_evolution",
             "make_hamiltonian_learning", "make_quantum_labels", "make_engineered_kernel",
             "quantum_selftest", "quantum_cli"]
    return {name: load_module(f"qbiocode.data_generation.{name}",
                              f"qbiocode/data_generation/{name}.py") for name in names}


_M = _load()
core = _M["quantum_core"]
quantum_cli = _M["quantum_cli"]

FAMILIES = {
    "gs": (_M["make_ground_state"].generate_ground_state_datasets,
           {"n_qubits": 4, "n_samples": 16, "label": "sparse", "kappa": 0.5}, True),
    "te": (_M["make_time_evolution"].generate_time_evolution_datasets,
           {"n_qubits": 4, "n_samples": 16, "taus": [0.5]}, True),
    "hl": (_M["make_hamiltonian_learning"].generate_hamiltonian_learning_datasets,
           {"n_qubits": 4, "n_samples": 16, "times": [0.5], "shots": 0}, False),
    "ql": (_M["make_quantum_labels"].generate_quantum_label_datasets,
           {"n_qubits": 4, "n_samples": 16, "encoding": "zz", "tau": 1.0}, False),
    "eng": (_M["make_engineered_kernel"].generate_engineered_kernel_datasets,
            {"n_qubits": 4, "n_samples": 16, "gamma_q": 1.0}, False),
}
#: Families with a population to draw a reference from (te's is its whole input cube).
REFERENCED = ["gs", "hl", "ql", "te"]


def generate(family, path, **overrides):
    function, kwargs, _ = FAMILIES[family]
    if family in ("gs", "hl", "ql") and overrides.get("threshold_from") == "reference":
        overrides.setdefault("n_reference", 64)
    return function(save_path=str(path), **{**kwargs, **overrides})


def names(path):
    return sorted(p.stem for p in (path / "x_view").glob("*.csv"))


def only(path):
    found = names(path)
    assert len(found) == 1, found
    return found[0]


def view(path, which, name):
    return pd.read_csv(path / which / f"{name}.csv")


def meta_on_disk(path, name):
    return json.loads((path / "meta" / f"{name}.json").read_text(encoding="utf-8"))


class TestTheDefaultIsTheMedianRule:
    """Off-by-default: the shipped corpus must keep reproducing byte for byte."""

    @pytest.mark.parametrize("family", sorted(FAMILIES))
    def test_explicit_defaults_write_the_same_bytes(self, family, tmp_path):
        generate(family, tmp_path / "implicit")
        generate(family, tmp_path / "explicit", h2=1.0, prevalence=0.5,
                 threshold_from="sample", label_seed=None)
        implicit, explicit = tmp_path / "implicit", tmp_path / "explicit"
        files = sorted(p.relative_to(implicit) for p in implicit.rglob("*") if p.is_file())
        assert files == sorted(p.relative_to(explicit) for p in explicit.rglob("*") if p.is_file())
        for rel in files:
            assert (implicit / rel).read_bytes() == (explicit / rel).read_bytes(), rel
        name = only(implicit)
        assert "label_model" not in meta_on_disk(implicit, name)
        assert not (implicit / "meta" / f"{name}_label.npz").exists()

    @pytest.mark.parametrize("margin", [0.0, 0.05, 0.3])
    def test_the_core_rule_reduces_to_the_median_threshold(self, margin):
        F = np.random.default_rng(0).normal(size=101)
        y, keep, info = core.liability_labels(F, margin)
        thr, keep0 = core.threshold(F, margin)
        assert info == {"threshold": thr}
        assert np.array_equal(keep, keep0)
        assert np.array_equal(y, (F > thr).astype(int))


class TestTheLiabilityLabel:
    """The noisy label: paired with the clean one, and reproducible from what is written."""

    @pytest.mark.parametrize("family", sorted(FAMILIES))
    def test_noise_moves_labels_and_never_features(self, family, tmp_path):
        generate(family, tmp_path / "clean")
        generate(family, tmp_path / "noisy", h2=0.5)
        clean, noisy = only(tmp_path / "clean"), only(tmp_path / "noisy")
        assert noisy == clean + "_h2-0.5"
        _, _, has_phi = FAMILIES[family]
        for which in ("x_view", "phi_view") if has_phi else ("x_view",):
            a, b = view(tmp_path / "clean", which, clean), view(tmp_path / "noisy", which, noisy)
            pd.testing.assert_frame_equal(a.iloc[:, :-1], b.iloc[:, :-1])
        assert np.array_equal(np.load(tmp_path / "clean" / "meta" / f"{clean}_F.npy"),
                              np.load(tmp_path / "noisy" / "meta" / f"{noisy}_F.npy"))
        a = view(tmp_path / "clean", "x_view", clean)["label"]
        b = view(tmp_path / "noisy", "x_view", noisy)["label"]
        assert (a != b).any(), "h2=0.5 flipped no label"

    @pytest.mark.parametrize("family", sorted(FAMILIES))
    @pytest.mark.parametrize("h2", [1.0, 0.6])
    def test_the_written_label_is_the_recorded_rule(self, family, h2, tmp_path):
        metas = generate(family, tmp_path, h2=h2, prevalence=0.25)
        name, meta = only(tmp_path), metas[0]
        lm = meta["label_model"]
        assert lm == meta_on_disk(tmp_path, name)["label_model"]
        assert lm["kind"] == "liability_threshold" and lm["h2"] == h2
        F = np.load(tmp_path / "meta" / f"{name}_F.npy")
        y = view(tmp_path, "x_view", name)["label"].to_numpy()
        arr = np.load(tmp_path / "meta" / f"{name}_label.npz")
        z = arr["z"]
        np.testing.assert_allclose(z, (F - lm["mu"]) / lm["sd"], rtol=0, atol=1e-12)
        if h2 == 1.0:
            assert "e" not in arr.files
            assert np.array_equal(y, (F > meta["threshold"]).astype(int))
            assert np.array_equal(arr["posterior"], y.astype(float))
        else:
            a, b = np.sqrt(h2), np.sqrt(1 - h2)
            assert np.array_equal(y, (a * z + b * arr["e"] > lm["t"]).astype(int))
            np.testing.assert_allclose(arr["posterior"], ndtr((a * z - lm["t"]) / b), atol=1e-12)
            # threshold is the noise-free boundary in F units, where p* = 1/2
            np.testing.assert_allclose(meta["threshold"], lm["mu"] + lm["sd"] * lm["t"] / a)

    @pytest.mark.parametrize("family", sorted(FAMILIES))
    @pytest.mark.parametrize("h2", [1.0, 0.6])
    def test_a_sample_threshold_hits_the_prevalence(self, family, h2, tmp_path):
        meta = generate(family, tmp_path, h2=h2, prevalence=0.25)[0]
        assert only(tmp_path).endswith("_pi-0.25")
        assert meta["class_balance"] == pytest.approx(0.25, abs=1.0 / meta["n_rows"])

    @pytest.mark.parametrize("family", sorted(FAMILIES))
    def test_the_bayes_diagnostics_are_those_of_the_written_posterior(self, family, tmp_path):
        meta = generate(family, tmp_path, h2=0.5)[0]
        name = only(tmp_path)
        d = meta["label_model"]["diagnostics"]
        y = view(tmp_path, "x_view", name)["label"].to_numpy()
        post = np.load(tmp_path / "meta" / f"{name}_label.npz")["posterior"]
        pos, neg = post[y == 1], post[y == 0]
        auc = np.mean((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None]))
        assert d["bayes_auc"] == pytest.approx(auc)
        ba = 0.5 * (np.mean(pos > 0.5) + np.mean(neg <= 0.5))
        assert d["bayes_balanced_accuracy"] == pytest.approx(ba)
        F = np.load(tmp_path / "meta" / f"{name}_F.npy")
        assert d["label_noise_rate"] == pytest.approx(np.mean(y != (F > meta["threshold"])))
        assert 0.0 < d["label_noise_rate"] < 0.5

    def test_a_noise_free_rung_has_a_perfect_ceiling(self, tmp_path):
        d = generate("ql", tmp_path, prevalence=0.25)[0]["label_model"]["diagnostics"]
        assert d == {"bayes_auc": 1.0, "bayes_balanced_accuracy": 1.0, "label_noise_rate": 0.0}

    def test_a_label_seed_redraws_labels_only(self, tmp_path):
        generate("ql", tmp_path, h2=0.5, label_seed=1)
        generate("ql", tmp_path, h2=0.5, label_seed=2)
        one, two = names(tmp_path)
        assert one.endswith("_h2-0.5_ls1") and two.endswith("_h2-0.5_ls2")
        a, b = view(tmp_path, "x_view", one), view(tmp_path, "x_view", two)
        pd.testing.assert_frame_equal(a.iloc[:, :-1], b.iloc[:, :-1])
        assert (a["label"] != b["label"]).any()

    def test_a_margin_is_measured_from_the_noise_free_boundary(self, tmp_path):
        meta = generate("hl", tmp_path, h2=0.5, margin=0.05)[0]
        F = np.load(tmp_path / "meta" / f"{only(tmp_path)}_F.npy")
        assert meta["n_rows"] < 16
        assert (np.abs(F - meta["threshold"]) >= 0.05).all()

    def test_a_median_label_rule_string_is_rewritten(self, tmp_path):
        meta = generate("hl", tmp_path, h2=0.5)[0]
        assert "median" not in meta["label_rule"] and "label_model" in meta["label_rule"]


class TestTheReferenceThreshold:
    """A population threshold: shared by every seed, unlike a sample median."""

    @pytest.mark.parametrize("family", REFERENCED)
    @pytest.mark.parametrize("h2", [1.0, 0.6])
    def test_a_reference_threshold_is_recorded(self, family, h2, tmp_path):
        meta = generate(family, tmp_path, h2=h2, threshold_from="reference")[0]
        assert "_ref" in only(tmp_path)
        lm = meta["label_model"]
        assert lm["threshold_from"] == "reference"
        assert lm["n_reference"] == (16 if family == "te" else 64)

    def test_seeds_of_one_concept_share_one_rule(self, tmp_path):
        ref = generate("ql", tmp_path / "ref", random_state=[0, 1], concept_seed=7,
                       h2=0.6, threshold_from="reference")
        rules = [{k: m["label_model"][k] for k in ("mu", "sd", "t")} for m in ref]
        assert rules[0] == rules[1]
        assert ref[0]["threshold"] == ref[1]["threshold"]
        sample = generate("ql", tmp_path / "sample", random_state=[0, 1], concept_seed=7, h2=0.6)
        assert sample[0]["threshold"] != sample[1]["threshold"]

    def test_te_thresholds_on_its_whole_input_cube(self, tmp_path):
        # 16 rows at n = 4 enumerate the whole cube, so the reference is the sample itself.
        meta = generate("te", tmp_path, prevalence=0.25, threshold_from="reference")[0]
        F = np.load(tmp_path / "meta" / f"{only(tmp_path)}_F.npy")
        assert meta["label_model"]["mu"] == pytest.approx(F.mean())
        assert meta["threshold"] == pytest.approx(np.quantile(F, 0.75))

    @pytest.mark.parametrize("h2", [1.0, 0.7, 0.3])
    @pytest.mark.parametrize("prevalence", [0.5, 0.2])
    def test_the_reference_carries_the_prevalence(self, h2, prevalence):
        rng = np.random.default_rng(1)
        F_ref, F = rng.gamma(2.0, size=4000), rng.gamma(2.0, size=50)
        _, _, info = core.liability_labels(F, h2=h2, prevalence=prevalence, F_ref=F_ref)
        lm = info["label_model"]
        zr = (F_ref - lm["mu"]) / lm["sd"]
        if h2 == 1.0:
            share = np.mean(F_ref > info["threshold"])
        else:
            share = np.mean(ndtr((np.sqrt(h2) * zr - lm["t"]) / np.sqrt(1 - h2)))
        assert share == pytest.approx(prevalence, abs=1e-3)

    def test_eng_refuses_a_reference(self, tmp_path):
        with pytest.raises(ValueError, match="no population"):
            generate("eng", tmp_path, threshold_from="reference")
        assert not (tmp_path / "x_view").exists()


class TestTheKnobsAreValidated:
    """Refused before anything is computed or written."""

    @pytest.mark.parametrize("knobs, match", [
        ({"h2": 0.0}, "h2 must lie"),
        ({"h2": 1.5}, "h2 must lie"),
        ({"h2": float("nan")}, "h2 must lie"),
        ({"prevalence": 0.0}, "prevalence"),
        ({"prevalence": 1.0}, "prevalence"),
        ({"threshold_from": "population"}, "threshold_from"),
        ({"threshold_from": "reference", "n_reference": 1}, "n_reference"),
        ({"label_seed": 3}, "label_seed"),
        ({"h2": 0.5, "label_seed": -1}, "label_seed"),
    ])
    def test_a_bad_knob_is_refused(self, knobs, match, tmp_path):
        with pytest.raises(ValueError, match=match):
            generate("ql", tmp_path, **knobs)
        assert not (tmp_path / "x_view").exists()


class TestALadder:
    """The intended use: one configuration at several rungs, paired row for row."""

    def test_a_ladder_writes_one_dataset_per_rung_on_identical_features(self, tmp_path):
        metas = generate("gs", tmp_path, h2=[1.0, 0.8, 0.5], prevalence=[0.5, 0.25])
        written = names(tmp_path)
        assert len(metas) == len(written) == 6
        base = "gs_sparse_n4_k0.5_s0"
        assert set(written) == {base + s for s in (
            "", "_pi-0.25", "_h2-0.8", "_h2-0.8_pi-0.25", "_h2-0.5", "_h2-0.5_pi-0.25")}
        first = view(tmp_path, "phi_view", base).iloc[:, :-1]
        for name in written:
            pd.testing.assert_frame_equal(view(tmp_path, "phi_view", name).iloc[:, :-1], first)

    def test_an_explicit_name_cannot_cover_a_ladder(self, tmp_path):
        with pytest.raises(ValueError, match="configurations"):
            generate("ql", tmp_path, name="mine", h2=[1.0, 0.5])


class TestTheCommandLine:
    """The flags reach every generator, including the two that take no ``n_reference``."""

    def test_the_flags_write_a_liability_dataset(self, tmp_path):
        assert quantum_cli.main(["ql", "--n", "4", "--N", "16", "--h2", "0.6", "--prevalence",
                                 "0.25", "--label-seed", "5", "--out", str(tmp_path)]) == 0
        name = only(tmp_path)
        assert name.endswith("_h2-0.6_pi-0.25_ls5")
        lm = meta_on_disk(tmp_path, name)["label_model"]
        assert (lm["h2"], lm["prevalence"], lm["noise_seed"]) == (0.6, 0.25, 5)

    @pytest.mark.parametrize("argv", [
        ["te", "--n", "4", "--N", "16", "--taus", "0.5", "--threshold-from", "reference"],
        ["hl", "--n", "4", "--N", "16", "--times", "0.5", "--threshold-from", "reference",
         "--n-reference", "32"],
        ["eng", "--n", "4", "--N", "16", "--h2", "0.7"],
    ])
    def test_each_family_accepts_the_flags_it_is_given(self, argv, tmp_path):
        assert quantum_cli.main(argv + ["--out", str(tmp_path)]) == 0
        assert "label_model" in meta_on_disk(tmp_path, only(tmp_path))
