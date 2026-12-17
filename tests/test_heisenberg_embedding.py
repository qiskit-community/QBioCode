"""Tests for the Heisenberg Hamiltonian-evolution embedding and the in-fold ``input_range``.

``encoding='heisenberg'`` is the embedding of Huang et al. 2021 (E3) as qml-benchmarks'
``ProjectedQuantumKernel`` builds it: ``n`` features on an open chain of ``n + 1`` qubits,
a fixed random product state, then ``T`` Trotter steps of
``exp(-i tau x_j (XX + YY + ZZ)_{j,j+1} / 2)`` with ``tau = t n / T``, ``t = 1/3``.

Pinned here:

* the circuit against a dense ``expm`` reference that shares no code with it;
* a physical invariant the map must have: XX + YY + ZZ = 2 SWAP - I commutes with total
  spin, so ``sum_q <X_q>``, ``sum_q <Y_q>`` and ``sum_q <Z_q>`` do not depend on ``x``;
* statevector and Aer MPS agreement, including a 2-RDM pool on ``n + 1`` qubits;
* that ``compute_qpl``/``compute_pqk`` size the projection by the circuit (``3(n + 1)``),
  refuse the estimator path, and key the cache on ``input_range``;
* that ``input_range`` is fitted on the training rows only;
* that the Pauli maps are untouched (same width, same Aer template).
"""

import os

import numpy as np
import pytest
from scipy.linalg import expm

from qiskit.quantum_info import SparsePauliOp, Statevector

from qbiocode.learning.compute_fold import fold_fixed, function_param_names
from qbiocode.learning.compute_pqk import compute_pqk
from qbiocode.learning.compute_qpl import compute_qpl
from qbiocode.utils import qutils
from qbiocode.utils.projection import (
    AerMPSFeatureMapProjector,
    StatevectorFeatureMapProjector,
    make_projector,
)
from qbiocode.utils.qelm_features import RDM_MEASUREMENTS, qelm_observables


# --------------------------------------------------------------------------- reference

def _reference_rdm1(x, reps, t=1 / 3, seed=42):
    """<X>, <Y>, <Z> per qubit, (3, n + 1), from dense matrices only."""
    n = len(x)
    nq = n + 1

    def rz(a):
        return np.diag([np.exp(-1j * a / 2), np.exp(1j * a / 2)])

    def ry(a):
        c, s = np.cos(a / 2), np.sin(a / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)

    psi = np.array([1.0 + 0j])
    angles = np.random.default_rng(seed).uniform(size=(nq, 3)) * 2 * np.pi
    for a0, a1, a2 in angles:
        psi = np.kron(rz(a2) @ ry(a1) @ rz(a0) @ np.array([1, 0], dtype=complex), psi)
    tau = t * n / reps
    bonds = [sum(SparsePauliOp.from_sparse_list([(p + p, [j, j + 1], 1.0)],
                                                num_qubits=nq).to_matrix() for p in "XYZ")
             for j in range(n)]
    for _ in range(reps):
        for j in range(n):
            psi = expm(-1j * tau * x[j] * bonds[j] / 2) @ psi
    sv = Statevector(psi)
    return np.array([[sv.expectation_value(
        SparsePauliOp.from_sparse_list([(p, [q], 1.0)], num_qubits=nq)).real
        for q in range(nq)] for p in "XYZ"])


def _rows(n_rows, n_features, seed=0):
    return np.random.default_rng(seed).uniform(-np.pi / 2, np.pi / 2, (n_rows, n_features))


# --------------------------------------------------------------------------- circuit

class TestTheCircuit:
    def test_n_features_drive_n_plus_one_qubits(self):
        fm, width = qutils.get_feature_map("heisenberg", 5, reps=3)
        assert (fm.num_qubits, fm.num_parameters, width) == (6, 5, 6)
        assert qutils.feature_map_width("heisenberg", 5) == 6
        ops = fm.count_ops()
        assert ops["rxx"] == ops["ryy"] == ops["rzz"] == 5 * 3
        assert ops["rz"] == 2 * 6 and ops["ry"] == 6

    def test_the_pauli_maps_keep_one_qubit_per_feature(self):
        for enc in ("Z", "ZZ", "P"):
            fm, width = qutils.get_feature_map(enc, 5, reps=2)
            assert fm.num_qubits == width == qutils.feature_map_width(enc, 5) == 5

    def test_only_an_open_chain_is_accepted(self):
        with pytest.raises(ValueError, match="entanglement must be 'linear'"):
            qutils.get_feature_map("heisenberg", 4, reps=1, entanglement="pairwise")

    @pytest.mark.parametrize("n, reps", [(3, 1), (4, 3), (5, 2), (4, 5)])
    def test_matches_a_dense_expm_reference(self, n, reps):
        proj = StatevectorFeatureMapProjector(n, encoding="heisenberg", reps=reps)
        for x in _rows(3, n, seed=n + reps):
            np.testing.assert_allclose(proj.project_row(x), _reference_rdm1(x, reps),
                                       atol=1e-10)

    def test_zero_input_leaves_the_fixed_product_state(self):
        # Every bond gate is the identity at x = 0, so each qubit keeps the Bloch vector of
        # RZ(a2) RY(a1) RZ(a0)|0> = (sin a1 cos a2, sin a1 sin a2, cos a1). The first RZ
        # only phases |0>, as in qml-benchmarks' qml.Rot on |0>.
        n = 4
        a = np.random.default_rng(qutils.HEISENBERG_SEED).uniform(size=(n + 1, 3)) * 2 * np.pi
        bloch = np.array([np.sin(a[:, 1]) * np.cos(a[:, 2]),
                          np.sin(a[:, 1]) * np.sin(a[:, 2]),
                          np.cos(a[:, 1])])
        got = StatevectorFeatureMapProjector(n, encoding="heisenberg", reps=3).project_row(
            np.zeros(n))
        np.testing.assert_allclose(got, bloch, atol=1e-12)

    def test_total_spin_is_conserved(self):
        # SU(2) symmetry of the isotropic chain: three linear combinations of the 3(n+1)
        # features are constant, whatever the input, Trotter step count or bandwidth.
        n = 5
        proj = StatevectorFeatureMapProjector(n, encoding="heisenberg", reps=3)
        sums = np.array([proj.project_row(3.0 * x).sum(axis=1) for x in _rows(6, n)])
        np.testing.assert_allclose(sums, np.broadcast_to(sums[0], sums.shape), atol=1e-10)
        # ...while the individual features do vary.
        assert np.ptp(np.array([proj.project_row(x) for x in _rows(6, n)]), axis=0).min() > 1e-3


# --------------------------------------------------------------------------- projectors

class TestTheProjectors:
    @pytest.mark.parametrize("reps", [1, 3, 5])
    def test_aer_mps_matches_the_statevector(self, reps):
        n = 6
        sv = StatevectorFeatureMapProjector(n, encoding="heisenberg", reps=reps)
        mps = AerMPSFeatureMapProjector(n, encoding="heisenberg", reps=reps)
        assert mps.n_qubits == sv.n_qubits == n + 1 and mps.n_features == n
        X = _rows(4, n, seed=reps)
        np.testing.assert_allclose(mps.project(X, progress_every=0),
                                   sv.project(X, progress_every=0), atol=1e-8)

    def test_the_aer_template_keeps_the_native_heisenberg_gates(self):
        mps = AerMPSFeatureMapProjector(4, encoding="heisenberg", reps=2)
        ops = mps.circuit.count_ops()
        assert ops.get("rxx") == ops.get("ryy") == ops.get("rzz") == 8
        assert "cx" not in ops

    def test_the_pauli_templates_are_unchanged(self):
        mps = AerMPSFeatureMapProjector(4, encoding="ZZ", reps=2, entanglement="linear")
        ops = mps.circuit.count_ops()
        assert not {"rxx", "ryy", "rzz"} & set(ops)
        assert mps.n_qubits == mps.n_features == 4

    def test_a_two_body_pool_is_measured_on_n_plus_one_qubits(self):
        n = 5
        pool = qelm_observables(n + 1, RDM_MEASUREMENTS["rdm2_nn"])
        sv = StatevectorFeatureMapProjector(n, encoding="heisenberg", reps=2,
                                            observables=pool)
        mps = AerMPSFeatureMapProjector(n, encoding="heisenberg", reps=2, observables=pool)
        X = _rows(3, n)
        got = mps.project(X, progress_every=0)
        assert got.shape == (3, 3 * (n + 1) + 9 * n)
        np.testing.assert_allclose(got, sv.project(X, progress_every=0), atol=1e-8)

    def test_a_row_of_the_wrong_length_is_refused(self):
        for cls in (StatevectorFeatureMapProjector, AerMPSFeatureMapProjector):
            with pytest.raises(ValueError, match="value"):
                cls(4, encoding="heisenberg", reps=1).project_row(np.zeros(5))

    def test_make_projector_routes_it(self):
        assert isinstance(make_projector(4, encoding="heisenberg", reps=3),
                          AerMPSFeatureMapProjector)
        for backend in ("quimb_mps", "quimb_permmps", "quimb_exact"):
            with pytest.raises(ValueError, match="statevector' or 'aer_mps"):
                make_projector(4, encoding="heisenberg", reps=1, backend=backend)
        with pytest.raises(ValueError, match="fourier"):
            make_projector(4, encoding="heisenberg", reps=1, backend="fourier")

    def test_one_qubit_per_feature_arms_refuse_it(self):
        with pytest.raises(ValueError, match="n \\+ 1 qubits"):
            qutils.require_one_qubit_per_feature("heisenberg", "compute_qsvc")
        for enc in ("Z", "ZZ", "P"):
            qutils.require_one_qubit_per_feature(enc, "compute_qsvc")


# --------------------------------------------------------------------------- input_range

class TestInputRange:
    def test_fitted_on_the_training_rows_only(self):
        X_fit = np.array([[0.0, 5.0], [2.0, 5.0], [4.0, 5.0]])
        X_other = np.array([[6.0, 7.0]])
        lo, hi = -np.pi / 2, np.pi / 2
        a, b = qutils.rescale_to_range((lo, hi), X_fit, X_other)
        np.testing.assert_allclose(a[:, 0], [lo, 0.0, hi])
        # Outside the fitted range, unclipped; a column constant on the fit rows maps to
        # the middle of the range and stays there.
        np.testing.assert_allclose(b, [[hi + np.pi / 2, 0.0]])
        np.testing.assert_allclose(a[:, 1], 0.0)

    def test_none_returns_the_rows_unchanged(self):
        X = np.arange(6.0).reshape(3, 2)
        (got,) = qutils.rescale_to_range(None, X)
        np.testing.assert_array_equal(got, X)

    @pytest.mark.parametrize("bad", [1.0, [1.0], [1.0, 0.0], [0.0, np.inf], ["a", 1]])
    def test_a_malformed_range_is_refused(self, bad):
        with pytest.raises(ValueError, match="input_range"):
            qutils.resolve_input_range(bad)

    def test_a_config_value_reaches_every_trial(self):
        # split_mode: manifest -- qpl_args.input_range arrives as default_params and must
        # be fixed for the trials and the refit, not dropped as an unknown key.
        for fn, model in ((compute_qpl, "qpl"), (compute_pqk, "pqk")):
            fixed = fold_fixed(model, {"encoding": ["heisenberg"], "reps": [1, 3]},
                               {"encoding": "heisenberg", "input_range": [-1.5, 1.5]},
                               function_param_names(fn))
            assert fixed["input_range"] == [-1.5, 1.5]


# --------------------------------------------------------------------------- pipelines

def _problem(n_features=4, n_train=16, n_test=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 3, (n_train + n_test, n_features))       # not on any fixed scale
    y = (X[:, 0] > 0).astype(int)
    return X[:n_train], X[n_train:], y[:n_train], y[n_train:]


def _args(tmp_path, **extra):
    args = dict(backend="simulator", seed=42, q_seed=42, shots=1024, resil_level=1,
                average="weighted", multi_class="raise", grid_search=False,
                cross_validation=3, qpl_projection_dir=str(tmp_path / "qpl"),
                pqk_projection_dir=str(tmp_path / "pqk"))
    args.update(extra)
    return args


def _qpl(tmp_path, X_train, X_test, y_train, y_test, **kw):
    return compute_qpl(X_train, X_test, y_train, y_test,
                       _args(tmp_path, projection_backend="statevector"), data_key="h",
                       encoding="heisenberg", entanglement="linear", reps=2,
                       classical_models=["lr"], **kw)


def _projections(directory, suffix):
    return {f: np.load(os.path.join(directory, f))
            for f in sorted(os.listdir(directory)) if f.endswith(suffix)}


class TestThePipelines:
    def test_qpl_projects_three_n_plus_one_columns(self, tmp_path):
        X_train, X_test, y_train, y_test = _problem()
        frame = _qpl(tmp_path, X_train, X_test, y_train, y_test,
                     input_range=[-np.pi / 2, np.pi / 2])
        (train,) = _projections(tmp_path / "qpl", "_train.npy").values()
        assert train.shape == (len(X_train), 3, 5)
        assert "input_range" in str(frame.iloc[0].to_dict())

    def test_qpl_train_projection_ignores_the_test_rows(self, tmp_path):
        # The scale is fitted on the training rows, so swapping the held-out rows changes
        # the cache key (it names both splits) but not one training feature.
        X_train, X_test, y_train, y_test = _problem()
        _qpl(tmp_path / "a", X_train, X_test, y_train, y_test, input_range=[-1.0, 1.0])
        _qpl(tmp_path / "b", X_train, 10 * X_test, y_train, y_test, input_range=[-1.0, 1.0])
        (a,) = _projections(tmp_path / "a" / "qpl", "_train.npy").values()
        (b,) = _projections(tmp_path / "b" / "qpl", "_train.npy").values()
        np.testing.assert_array_equal(a, b)

    def test_input_range_is_part_of_the_cache_key(self, tmp_path):
        X_train, X_test, y_train, y_test = _problem()
        _qpl(tmp_path, X_train, X_test, y_train, y_test, input_range=[-1.0, 1.0])
        _qpl(tmp_path, X_train, X_test, y_train, y_test, input_range=[-0.5, 0.5])
        assert len(_projections(tmp_path / "qpl", "_train.npy")) == 2

    def test_the_estimator_path_is_refused(self, tmp_path):
        X_train, X_test, y_train, y_test = _problem()
        for fn, extra in ((compute_qpl, {"classical_models": ["lr"]}), (compute_pqk, {})):
            with pytest.raises(ValueError, match="needs projection_backend"):
                fn(X_train, X_test, y_train, y_test, _args(tmp_path), data_key="h",
                   encoding="heisenberg", entanglement="linear", reps=1, **extra)

    @pytest.mark.parametrize("reservoir_reps", [0, 1])
    def test_qelm_refuses_it(self, tmp_path, reservoir_reps):
        # QELM sizes its observables and its reservoir by the feature count. On the
        # n + 1-qubit chain the extra qubit went unmeasured (reservoir_reps=0: 3n columns,
        # no error) or the reservoir did not fit (>= 1: a width error naming neither).
        from qbiocode.learning.compute_qelm import compute_qelm

        X_train, X_test, y_train, y_test = _problem()
        args = _args(tmp_path, projection_backend="statevector",
                     qelm_projection_dir=str(tmp_path / "qelm"))
        with pytest.raises(ValueError, match="compute_qelm assumes one qubit per feature"):
            compute_qelm(X_train, X_test, y_train, y_test, args, data_key="h",
                         encoding="heisenberg", entanglement="linear", reps=1,
                         reservoir_reps=reservoir_reps)
        assert not (tmp_path / "qelm").exists()

    def test_pqk_projects_three_n_plus_one_columns(self, tmp_path):
        X_train, X_test, y_train, y_test = _problem()
        compute_pqk(X_train, X_test, y_train, y_test,
                    _args(tmp_path, projection_backend="aer_mps"), data_key="h",
                    encoding="heisenberg", entanglement="linear", reps=3,
                    input_range=[-np.pi / 2, np.pi / 2])
        (train,) = _projections(tmp_path / "pqk", "_train.npy").values()
        assert np.prod(train.shape[1:]) == 3 * 5

    def test_a_pauli_run_without_input_range_keeps_its_cache_key(self, tmp_path):
        # input_range=None must not enter the fingerprint: the caches on disk stay valid.
        X_train, X_test, y_train, y_test = _problem()
        kw = dict(data_key="z", encoding="ZZ", entanglement="linear", reps=1,
                  classical_models=["lr"])
        args = _args(tmp_path, projection_backend="statevector")
        compute_qpl(X_train, X_test, y_train, y_test, args, **kw)
        compute_qpl(X_train, X_test, y_train, y_test, args, input_range=None, **kw)
        assert len(_projections(tmp_path / "qpl", "_train.npy")) == 1


class TestPauliMapsRescaledOnTheEstimatorPath:
    """``input_range`` on the Pauli maps' hand-built estimator path (no projection_backend),
    the path the 8-qubit runs take: rescaling in the arm must equal handing it rows already
    MinMax-scaled on the training rows, with bandwidth applied after the rescale."""

    @staticmethod
    def _prescaled(X_train, X_test):
        lo, span = X_train.min(axis=0), np.ptp(X_train, axis=0)
        return (X_train - lo) / span, (X_test - lo) / span

    @pytest.mark.parametrize("fn, extra, sub", [
        (compute_qpl, {"classical_models": ["lr"]}, "qpl"),
        (compute_pqk, {}, "pqk"),
    ])
    def test_equals_prescaled_rows(self, tmp_path, fn, extra, sub):
        X_train, X_test, y_train, y_test = _problem()
        kw = dict(data_key="z", encoding="ZZ", entanglement="linear", reps=1,
                  bandwidth=0.5, **extra)
        args = dict(backend="statevector_simulator")
        fn(X_train, X_test, y_train, y_test, _args(tmp_path / "a", **args),
           input_range=[0.0, 1.0], **kw)
        A_train, A_test = self._prescaled(X_train, X_test)
        fn(A_train, A_test, y_train, y_test, _args(tmp_path / "b", **args), **kw)
        for suffix in ("_train.npy", "_test.npy"):
            (a,) = _projections(tmp_path / "a" / sub, suffix).values()
            (b,) = _projections(tmp_path / "b" / sub, suffix).values()
            np.testing.assert_allclose(a, b, atol=1e-12)
        # and it is not a no-op on these rows (they are not on [0, 1])
        fn(X_train, X_test, y_train, y_test, _args(tmp_path / "c", **args), **kw)
        (c,) = _projections(tmp_path / "c" / sub, "_train.npy").values()
        (a,) = _projections(tmp_path / "a" / sub, "_train.npy").values()
        assert not np.allclose(a, c)


class TestQsvcRescaled:
    """compute_qsvc's input_range: the same Gram matrix and predictions as rows already
    MinMax-scaled on the training rows, and recorded in the results; and the tuned path
    carries a qsvc_args value into every trial (fold_fixed)."""

    def test_equals_prescaled_rows(self, tmp_path):
        from qbiocode.learning.compute_qsvc import compute_qsvc
        X_train, X_test, y_train, y_test = _problem()
        lo, span = X_train.min(axis=0), np.ptp(X_train, axis=0)
        args = _args(tmp_path, backend="statevector_simulator")
        kw = dict(data_key="q", encoding="ZZ", entanglement="linear", reps=1, bandwidth=0.5, C=1.0)
        a = compute_qsvc(X_train, X_test, y_train, y_test, args, input_range=[0.0, 1.0], **kw)
        b = compute_qsvc((X_train - lo) / span, (X_test - lo) / span, y_train, y_test, args, **kw)
        for col in ("y_predicted_qsvc", "y_score_qsvc"):
            np.testing.assert_allclose(np.asarray(a[col].iloc[0], float),
                                       np.asarray(b[col].iloc[0], float), atol=1e-9)
        assert "input_range" in str(a["results_qsvc"].iloc[0])
        assert "input_range" not in str(b["results_qsvc"].iloc[0])
        # and it is not a no-op on these rows (they are not on [0, 1])
        c = compute_qsvc(X_train, X_test, y_train, y_test, args, **kw)
        assert not np.allclose(np.asarray(a["y_score_qsvc"].iloc[0], float),
                               np.asarray(c["y_score_qsvc"].iloc[0], float))

    def test_a_config_value_reaches_every_trial(self):
        from qbiocode.learning.compute_qsvc import compute_qsvc
        fixed = fold_fixed("qsvc", {"encoding": ["Z", "ZZ"], "C": [0.1, 1.0]},
                           {"encoding": "ZZ", "pegasos": False, "input_range": [0, 1]},
                           function_param_names(compute_qsvc))
        assert fixed["input_range"] == [0, 1] and fixed["pegasos"] is False
