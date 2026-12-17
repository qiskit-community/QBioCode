"""The 'fourier' projection backend: classical features in a quantum projection's shape.

It is the control for QPL/PQK: same angles, same widths, no circuit. The strongest check
that the angles are right is that for the unentangled 'Z' feature map at reps=1 -- a
product state -- every column without a Z factor must equal the statevector projection
exactly, because there the quantum features ARE these Fourier features.
"""

from __future__ import annotations

from functools import reduce

import numpy as np
import pytest

from qbiocode.learning.compute_qpl import compute_qpl
from qbiocode.utils.projection import (
    CLASSICAL_BACKENDS,
    FourierFeatureProjector,
    choose_backend,
    make_projector,
)
from qbiocode.utils.qelm_features import RDM_MEASUREMENTS, qelm_observables


def _unit_map(x):
    """compute_qpl's 'unit' data map, copied so the test pins the convention."""
    coeff = x[0] / 2 if len(x) == 1 else reduce(lambda m, n: (m * n) / 2, x)
    try:
        return float(coeff)
    except (TypeError, ValueError):   # qiskit also calls it on Parameter expressions
        return coeff


X = np.random.default_rng(0).uniform(0, 3, (6, 4))


@pytest.mark.parametrize("data_map", [_unit_map, None], ids=["unit", "qiskit"])
def test_rdm1_matches_a_product_state_exactly(data_map):
    fourier = make_projector(4, encoding="Z", backend="fourier", data_map_func=data_map).project(X)
    quantum = make_projector(4, encoding="Z", reps=1, backend="statevector",
                             data_map_func=data_map).project(X)
    assert fourier.shape == quantum.shape == (6, 3, 4)
    np.testing.assert_allclose(fourier[:, :2, :], quantum[:, :2, :], atol=1e-10)
    # The Z slot is the second harmonic, where the product state's <Z> is 0.
    theta = X if data_map is _unit_map else 2 * X
    np.testing.assert_allclose(fourier[:, 2, :], np.cos(2 * theta), atol=1e-12)


def test_two_body_columns_without_z_match_too():
    pool = qelm_observables(4, RDM_MEASUREMENTS["rdm2_nn"])
    fourier = make_projector(4, encoding="Z", backend="fourier", data_map_func=_unit_map,
                             observables=pool).project(X)
    quantum = make_projector(4, encoding="Z", reps=1, backend="statevector",
                             data_map_func=_unit_map, observables=pool).project(X)
    assert fourier.shape == (6, 3 * 4 + 9 * 3)
    no_z = [i for i, (pauli, _) in enumerate(pool) if "Z" not in pauli]
    np.testing.assert_allclose(fourier[:, no_z], quantum[:, no_z], atol=1e-10)


def test_row_and_matrix_agree():
    p = FourierFeatureProjector(4, data_map_func=_unit_map)
    np.testing.assert_allclose(p.project_row(X[2]), p.project(X)[2])
    assert p.fidelity_estimate() is None and p.observed_max_bond() is None


def test_it_is_never_chosen_automatically():
    assert "fourier" in CLASSICAL_BACKENDS
    for n in (2, 8, 24, 40):
        for ent in ("linear", "full"):
            assert choose_backend(n, entanglement=ent) not in CLASSICAL_BACKENDS


@pytest.mark.parametrize("kwargs, match", [
    ({"max_bond": 4}, "max_bond"),
    ({"extra_circuit": object()}, "extra_circuit"),
])
def test_quantum_only_options_are_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_projector(4, encoding="Z", backend="fourier", **kwargs)


def test_the_width_is_checked():
    with pytest.raises(ValueError, match="wide"):
        FourierFeatureProjector(3).project(X)


def test_qpl_runs_on_it_and_caches_apart_from_the_quantum_projection(tmp_path):
    rng = np.random.default_rng(1)
    Xd = rng.uniform(0, 1, (16, 3))
    y = np.array([i % 2 for i in range(16)])

    def run(backend):
        args = dict(backend="simulator", seed=42, q_seed=42, shots=100, resil_level=1,
                    average="weighted", multi_class="raise", grid_search=False,
                    cross_validation=2, qpl_projection_dir=str(tmp_path),
                    projection_backend=backend)
        return compute_qpl(Xd[:12], Xd[12:], y[:12], y[12:], args, data_key="t",
                           encoding="Z", entanglement="linear", reps=1,
                           classical_models=["lr"], measurement="rdm2_nn")

    run("statevector")
    run("fourier")
    files = sorted(p.name for p in tmp_path.glob("*.npy"))
    # Two train/test pairs: the backend is in the cache key, so neither run read the
    # other's features.
    assert len(files) == 4, files
