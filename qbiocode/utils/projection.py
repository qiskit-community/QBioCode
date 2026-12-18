"""Feature-map projection backends, and a factory that picks the right one.

The projected-kernel paths (:mod:`qbiocode.learning.compute_pqk`,
:mod:`qbiocode.learning.compute_qpl`) need one number per Pauli per qubit --
``<X_k>``, ``<Y_k>``, ``<Z_k>`` -- for every data row. Several simulators can
produce that, and which is fastest depends on the feature map, not on taste:

=========================  ==================================================
situation                  fastest measured backend
=========================  ==================================================
bounded entanglement,      Aer's MPS (``"aer_mps"``), ~10x quimb, ~210x dense
``reps <= 6``
bounded entanglement,      quimb MPS (``"quimb_mps"``) -- Aer degrades much
``reps >= 7``              faster with depth
``entanglement="full"``,   dense statevector (``"statevector"``)
``n <= ~20``
``entanglement="full"``,   quimb exact contraction (``"quimb_exact"``); the
``n >= ~24``               dense statevector has blown up by then
=========================  ==================================================

Those boundaries were measured on this machine with the ZZ feature map; see
``tutorial/MPS_vs_Statevector_Scaling.ipynb`` for the sweeps behind them and
:func:`choose_backend` for the rule itself.

Every projector here exposes the same two methods, ``project_row(x)`` ->
``(3, n_qubits)`` and ``project(X, n_jobs=...)`` -> ``(n_rows, 3, n_qubits)``,
which is the layout ``compute_qpl``/``compute_pqk`` save and then flatten.

What is measured, and what measures it
--------------------------------------
Those shapes are the *default*, not the contract. Each projector takes an optional
``observables`` list of ``(pauli, qubits)`` specs
(:mod:`qbiocode.utils.qelm_features`), and ``None`` -- what ``compute_pqk`` and
``compute_qpl`` pass -- means the ``3n`` single-qubit Paulis above, in that order, so
their output is unchanged to the bit. A projector given an explicit pool returns
``(n_rows, n_observables)`` instead: two dimensions rather than three, because an
arbitrary pool has no ``(3, n_qubits)`` grid to fold into. A quantum extreme learning
machine is the caller that needs this, and it also appends a fixed random unitary to the
feature map through ``extra_circuit``; neither parameter changes anything for a caller
that omits both.

The qubit convention is index-based -- character ``i`` of ``pauli`` acts on
``qubits[i]`` -- and is documented, with the reason it is easy to get backwards, in
:mod:`qbiocode.utils.qelm_features`.
"""

from __future__ import annotations

import os

import numpy as np

from qbiocode.utils import qutils
from qbiocode.utils.mps_backend import MPSFeatureMapProjector
from qbiocode.utils.qelm_features import check_observables, default_observables

#: Backend names accepted by :func:`make_projector`. ``"fourier"`` is the one that is
#: not a quantum simulator: see :class:`FourierFeatureProjector`.
SUPPORTED_BACKENDS = ("statevector", "aer_mps", "quimb_mps", "quimb_permmps", "quimb_exact",
                      "fourier")

#: The classical control. Never chosen by :func:`choose_backend`, only by name.
CLASSICAL_BACKENDS = frozenset({"fourier"})

#: Entanglement patterns whose MPS bond dimension stays small -- single digits at
#: ``reps=1``. ``reverse_linear`` is the same nearest-neighbour chain as ``linear`` in
#: the opposite order, and measures identically (bond 2).
MPS_FRIENDLY_ENTANGLEMENT = frozenset(
    {"linear", "reverse_linear", "pairwise", "circular", "sca"}
)

#: Above this many repetitions quimb's MPS overtakes Aer's on bounded patterns
#: (measured crossover sits between reps 6 and 8 at n=20).
AER_MAX_REPS = 6

#: At or above this width, exact tensor-network contraction beats the dense
#: statevector on ``full`` entanglement (measured n=20 statevector wins, n=24 exact wins).
EXACT_MIN_QUBITS = 24


def _compose_extra(circuit, extra, n_qubits):
    """``circuit`` with ``extra`` appended, or ``circuit`` itself when ``extra`` is None.

    Validated here rather than left to qiskit, because both failure modes are quiet. An
    ``extra`` carrying free parameters would have a data row bound into *its* angles by
    ``assign_parameters`` -- qiskit binds by position across the whole circuit, so the
    row would be split between the feature map and the reservoir and the reservoir would
    stop being fixed. A narrower ``extra`` would compose onto qubits 0..m-1 only, which
    is a different circuit rather than an error.
    """
    if extra is None:
        return circuit
    if extra.num_parameters:
        raise ValueError(
            f"extra_circuit still has {extra.num_parameters} unbound parameter(s) "
            f"{[p.name for p in extra.parameters][:5]}; it is composed onto the "
            f"parameterised feature map, so a data row would be bound into its angles "
            f"and it would not be a fixed circuit. Bind it first (see "
            f"qbiocode.utils.qelm_features.qelm_reservoir, which returns a bound one)."
        )
    if extra.num_qubits != n_qubits:
        raise ValueError(
            f"extra_circuit is {extra.num_qubits} qubit(s) wide but the feature map is "
            f"{n_qubits}; composing it would leave the remaining qubits untouched "
            f"rather than fail. Build it at the same width."
        )
    composed = circuit.copy()
    composed.compose(extra, inplace=True)
    return composed


def resolve_observables(observables, n_qubits):
    """``(specs, row_shape)`` for a projector's ``observables`` argument.

    One function so the three projectors cannot drift on the rule that decides their
    output shape -- which is the rule a caller's ``.reshape`` and every cached ``.npy``
    on disk depend on.

    Args:
        observables (iterable or None): ``(pauli, qubits)`` specs, or ``None`` for the
            default ``3n`` single-qubit pool.
        n_qubits (int): Circuit width.

    Returns:
        tuple: ``(specs, row_shape)``. ``row_shape`` is ``(3, n_qubits)`` for the
        default pool -- the layout ``compute_pqk``/``compute_qpl`` have always saved --
        and ``(len(specs),)`` for an explicit one. The default keeps its two-dimensional
        row because those two modules, their caches and their width validation are all
        written against it.
    """
    if observables is None:
        return default_observables(n_qubits), (3, int(n_qubits))
    specs = check_observables(observables, n_qubits)
    return specs, (len(specs),)


def choose_backend(n_qubits, entanglement="linear", reps=1):
    """Return the measured-fastest backend name for a feature-map configuration.

    Args:
        n_qubits (int): number of features / qubits.
        entanglement (str): the feature map's entanglement pattern.
        reps (int): feature-map repetitions.

    Returns:
        str: one of :data:`SUPPORTED_BACKENDS`.

    Notes:
        This is a lookup of measured results, not a cost model -- it does not
        extrapolate. Outside the ranges that were swept (``n <= 256``,
        ``reps <= 12``) treat it as a starting guess and re-measure.
    """
    if entanglement not in MPS_FRIENDLY_ENTANGLEMENT:
        # 'full' (or a custom pattern we have not characterised): an MPS cannot
        # compress this state, so the choice is dense vs exact contraction.
        return "quimb_exact" if n_qubits >= EXACT_MIN_QUBITS else "statevector"
    return "aer_mps" if reps <= AER_MAX_REPS else "quimb_mps"


class StatevectorFeatureMapProjector:
    """Dense ``2**n`` statevector projection.

    This exists because the primitive the pipelines currently use,
    ``qiskit.primitives.StatevectorEstimator``, **re-simulates the circuit once per
    observable**. Measured at ``n=20``: 0.516 s for one observable, 10.07 s for twenty,
    exactly linear -- so the 3n observables this workload needs cost 30.5 s, against
    0.53 s for the identical numbers computed here. That is a ~58x overhead unrelated
    to simulation method, and it is the single cheapest speedup available to
    ``compute_qpl``/``compute_pqk``.

    Args:
        n_qubits (int): number of features -- also of qubits, except for an encoding in
            :data:`qbiocode.utils.qutils.EXTRA_QUBIT_FEATURE_MAPS` ('heisenberg'), which
            puts ``n`` features on ``n + 1`` qubits. ``self.n_qubits`` is always the
            circuit's width and ``self.n_features`` the row length it takes.
        encoding (str): ``'Z'``, ``'ZZ'``, ``'P'`` or ``'heisenberg'``, as
            :func:`qbiocode.utils.qutils.get_feature_map` accepts.
        reps (int): feature-map repetitions.
        entanglement (str): entanglement pattern.
        data_map_func (callable, optional): passed through to the feature map.
        observables (iterable or None): ``(pauli, qubits)`` specs to measure (see
            :mod:`qbiocode.utils.qelm_features`). ``None`` (the default) is the ``3n``
            single-qubit pool and a ``(3, n_qubits)`` row, unchanged.
        extra_circuit (QuantumCircuit or None): composed after the feature map and
            before the measurement -- a QELM's fixed random reservoir. Must be fully
            bound and the same width, so the feature map stays the only place a data
            row enters.

    Notes:
        Memory is the binding constraint: ``2**30`` complex128 amplitudes is 16 GiB,
        so this is unusable much past 30 qubits regardless of time.
    """

    def __init__(self, n_qubits, encoding="ZZ", reps=1, entanglement="linear",
                 data_map_func=None, observables=None, extra_circuit=None):
        from qiskit.quantum_info import SparsePauliOp

        self.n_features = int(n_qubits)
        self.encoding = encoding
        self.reps = reps
        self.entanglement = entanglement

        self.circuit, _ = qutils.get_feature_map(
            feature_map=encoding, feat_dimension=self.n_features, reps=reps,
            entanglement=entanglement, data_map_func=data_map_func,
        )
        # The circuit's width, read off the circuit: n for the Pauli maps, n + 1 for the
        # Heisenberg chain. Observables, the row shape and the reservoir are all sized
        # by it, so the extra qubit is measured like every other.
        self.n_qubits = self.circuit.num_qubits
        # Appended to the PARAMETERISED circuit, once, so the per-row path still binds
        # only the data and the reservoir's own angles are never rebound.
        self.circuit = _compose_extra(self.circuit, extra_circuit, self.n_qubits)
        self.observables, self._row_shape = resolve_observables(observables, self.n_qubits)
        # Built once. Each is a single-term operator, so expectation_value is a cheap
        # sparse contraction against an already-computed amplitude vector.
        #
        # `from_sparse_list`, not SparsePauliOp(label): it is index-based, so character
        # i of `pauli` acts on `qubits[i]` -- the convention qelm_features documents and
        # the quimb path below shares. A bare label would be little-endian and would
        # silently mirror every multi-qubit observable.
        self._operators = [
            SparsePauliOp.from_sparse_list(
                [(pauli, list(qubits), 1.0)], num_qubits=self.n_qubits
            )
            for pauli, qubits in self.observables
        ]

    def project_row(self, x):
        """Return one row's expectation values, shaped by the observable pool.

        ``(3, n_qubits)`` for the default pool -- ``<X>``, ``<Y>``, ``<Z>`` per qubit --
        and ``(n_observables,)`` for an explicit one.
        """
        from qiskit.quantum_info import Statevector

        x = np.asarray(x, dtype=float).ravel()
        if x.size != self.circuit.num_parameters:
            raise ValueError(
                f"x has {x.size} value(s) but the {self.encoding} feature map on "
                f"{self.n_qubits} qubits takes {self.circuit.num_parameters}."
            )
        sv = Statevector(self.circuit.assign_parameters(x))
        # One simulation, then every observable read off it -- the whole point of this
        # class.
        evs = [sv.expectation_value(o).real for o in self._operators]
        return np.asarray(evs).reshape(self._row_shape)

    def project(self, X, progress_every=100, n_jobs=1):
        """Project a design matrix; see :meth:`MPSFeatureMapProjector.project`."""
        return _project_matrix(self, X, progress_every, n_jobs)

    def fidelity_estimate(self):
        """Always exactly 1.0 -- a dense statevector performs no truncation."""
        return 1.0

    def observed_max_bond(self):
        """``None`` -- a dense statevector has no bond dimension."""
        return None


class AerMPSFeatureMapProjector:
    """Aer's matrix-product-state simulator, all 3n expectations in one run.

    Fastest of everything measured for bounded-entanglement maps at ``reps <= 6``.

    Notes:
        Two ordering traps, each of which costs 3-7x if missed:

        - Lower the feature map with ``basis_gates=...``, **not** by passing the
          simulator as a transpile target. A target applies Aer's default 63-qubit
          coupling map, which hard-fails above 63 qubits with
          ``CircuitTooWideForTarget`` and inserts routing SWAPs below it.
        - Transpile the *parameterised* circuit once and bind angles per row.
          Transpiling per row is 65-70% of the runtime at low reps and is not
          simulation work. ``save_expectation_value`` must be attached *after* the
          basis translation, which cannot represent it.
    """

    #: A basis Aer executes directly and every gate of which quimb also understands.
    BASIS = ("u", "p", "h", "rz", "rx", "ry", "cx", "cz")
    #: Added to BASIS for the Heisenberg chain only; native in Aer's MPS method.
    HEISENBERG_GATES = ("rxx", "ryy", "rzz")

    def __init__(self, n_qubits, encoding="ZZ", reps=1, entanglement="linear",
                 max_bond=None, data_map_func=None, observables=None,
                 extra_circuit=None):
        from qiskit import transpile
        from qiskit.quantum_info import SparsePauliOp
        from qiskit_aer import AerSimulator

        self.n_features = int(n_qubits)
        self.encoding = encoding
        self.reps = reps
        self.entanglement = entanglement
        self.max_bond = max_bond

        options = {"method": "matrix_product_state"}
        if max_bond:
            options["matrix_product_state_max_bond_dimension"] = max_bond
        self._sim = AerSimulator(**options)

        feature_map, _ = qutils.get_feature_map(
            feature_map=encoding, feat_dimension=self.n_features, reps=reps,
            entanglement=entanglement, data_map_func=data_map_func,
        )
        # Width from the circuit, as in the statevector projector: n + 1 for 'heisenberg'.
        self.n_qubits = feature_map.num_qubits
        self.observables, self._row_shape = resolve_observables(observables, self.n_qubits)
        # The Heisenberg chain is kept in rxx/ryy/rzz, which Aer's MPS method executes
        # natively: one two-qubit update per gate instead of the two CX each becomes in
        # BASIS. Measured at 49 qubits, 1 thread: 0.065 s/row against 0.110 at T=3,
        # identical values (and both within 2e-10 of a dense expm reference). The Pauli
        # maps keep BASIS, so their templates -- and their numbers -- are unchanged.
        basis = list(self.BASIS)
        if encoding in qutils.EXTRA_QUBIT_FEATURE_MAPS:
            basis += list(self.HEISENBERG_GATES)
        # Composed BEFORE the basis translation, so the reservoir is lowered into
        # Aer's basis along with the feature map -- the class docstring's second
        # ordering trap, for the same reason: transpiling it separately per row is not
        # simulation work.
        template = transpile(
            _compose_extra(feature_map, extra_circuit, self.n_qubits),
            basis_gates=basis, optimization_level=0,
        )
        # Labels are positional, not the Pauli string: two observables can share a
        # string on different qubits ('ZZ' on (0,1) and on (1,2)), so keying the result
        # dict by the string would silently collapse them onto one saved value.
        #
        # `from_sparse_list` for the operator, as in the statevector path -- NOT
        # `SparsePauliOp(pauli)` with a qubit list, which this used to do. That is safe
        # for the single-qubit default and wrong for anything wider: a bare label is
        # little-endian, so `SparsePauliOp('XY')` on [0, 1] is Y on qubit 0 and X on
        # qubit 1 -- mirrored against the index-based convention every other path here
        # uses.
        self._labels = []
        for index, (pauli, qubits) in enumerate(self.observables):
            label = f"obs{index}"
            template.save_expectation_value(
                SparsePauliOp.from_sparse_list(
                    [(pauli, list(qubits), 1.0)], num_qubits=self.n_qubits
                ),
                list(range(self.n_qubits)),
                label=label,
            )
            self._labels.append(label)
        self.circuit = template

    def project_row(self, x):
        x = np.asarray(x, dtype=float).ravel()
        if x.size != self.n_features:
            raise ValueError(
                f"x has {x.size} value(s) but this feature map takes {self.n_features}."
            )
        result = self._sim.run(self.circuit.assign_parameters(x), shots=1).result()
        if not result.success:
            raise RuntimeError(f"Aer simulation failed: {result.status}")
        data = result.data()
        return np.asarray(
            [float(data[label]) for label in self._labels]
        ).reshape(self._row_shape)

    def project(self, X, progress_every=100, n_jobs=1):
        return _project_matrix(self, X, progress_every, n_jobs)

    def fidelity_estimate(self):
        """``None`` -- Aer exposes no directly comparable truncation readout.

        This is the reason to prefer a quimb backend when you need to *know* whether
        a configuration truncated, even though Aer is faster at low reps.
        """
        return None

    def observed_max_bond(self):
        """``None`` -- not reported by this path."""
        return None


def _row_shape_of(projector):
    """One row's output shape. ``(3, n_qubits)`` unless an observable pool was given."""
    # getattr: MPSFeatureMapProjector is constructed by this module too, and a projector
    # built before this attribute existed (or a test double) means the default pool.
    return getattr(projector, "_row_shape", None) or (3, projector.n_qubits)


def _project_chunk(projector, chunk):
    """joblib worker: project a contiguous block of rows."""
    out = np.empty((len(chunk), *_row_shape_of(projector)))
    for i, row in enumerate(chunk):
        out[i] = projector.project_row(row)
    return out


def _project_matrix(projector, X, progress_every, n_jobs):
    """Shared ``project`` implementation for the non-quimb projectors."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D (n_rows, n_features); got shape {X.shape}.")

    if n_jobs == 1:
        out = np.empty((len(X), *_row_shape_of(projector)))
        for i, row in enumerate(X):
            if progress_every and i % progress_every == 0:
                print(f"at datapoint {i}")
            out[i] = projector.project_row(row)
        return out

    from joblib import Parallel, delayed

    n_workers = os.cpu_count() if n_jobs in (-1, None) else abs(n_jobs)
    chunks = np.array_split(X, max(1, min(n_workers, len(X))))
    blocks = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_project_chunk)(projector, c) for c in chunks
    )
    return np.concatenate(blocks, axis=0)


#: The per-angle basis :class:`FourierFeatureProjector` puts in each Pauli's slot.
FOURIER_BASIS = {
    "X": lambda theta: np.cos(theta),
    "Y": lambda theta: np.sin(theta),
    "Z": lambda theta: np.cos(2.0 * theta),
}


class FourierFeatureProjector:
    """Classical Fourier features, with the shape and layout of a quantum projection.

    The control for "do QPL's/PQK's quantum features carry anything a classical
    periodic feature map does not?" It runs no circuit. Each input ``x_k`` becomes the
    angle ``theta_k = 2 * phi(x_k)`` -- exactly the single-qubit rotation angle the
    ``'Z'`` feature map applies to qubit ``k`` (``phi`` is ``data_map_func``, identity
    when None; the pipelines' unit map makes ``theta_k = x_k``), after the same
    bandwidth scaling the caller has already applied. Then, per qubit,

    ====  ==================  =====================================================
    slot  feature             the quantum value it stands in for
    ====  ==================  =====================================================
    X     ``cos(theta)``      ``<X>`` of a ``Z``-encoded qubit at reps=1: identical
    Y     ``sin(theta)``      ``<Y>``: identical
    Z     ``cos(2 theta)``    ``<Z>``, which is 0 there; the second harmonic instead
    ====  ==================  =====================================================

    and a multi-qubit observable ``(P1 P2 ..., (i, j, ...))`` is the PRODUCT of its
    factors' features, ``f_P1(theta_i) * f_P2(theta_j) * ...`` -- the value a product
    state would give. So ``measurement='rdm1'`` gives ``3n`` columns and ``'rdm2_nn'``
    ``3n + 9(n-1)``, the same widths as the quantum arm, and a head fitted on either
    sees a matrix of the same shape: the comparison isolates what the circuit adds.

    For the ``'Z'`` encoding at reps=1 (a product state) the X and Y columns, and every
    two-body column without a Z factor, equal the statevector projection to machine
    precision -- which is both a test of this class and the reason it is the right
    control: an unentangled feature map *is* a classical Fourier map.

    ``encoding``, ``reps`` and ``entanglement`` have no meaning here and are not taken;
    a run on this backend should search only ``bandwidth``.

    Args:
        n_qubits (int): number of features ("qubits", for the shared layout).
        data_map_func (callable, optional): the feature map's data map, applied to a
            one-element array as the 'Z' map does. None means identity.
        observables (iterable or None): ``(pauli, qubits)`` specs, as for the quantum
            projectors. None is the ``3n`` single-qubit pool, ``(3, n_qubits)`` rows.
    """

    def __init__(self, n_qubits, data_map_func=None, observables=None):
        self.n_qubits = int(n_qubits)
        self.data_map_func = data_map_func
        self.observables, self._row_shape = resolve_observables(observables, self.n_qubits)
        self._default_layout = observables is None

    def _angles(self, X):
        """``theta = 2 * phi(x)`` elementwise, ``phi`` the data map (identity if None)."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_rows, n_features); got shape {X.shape}.")
        if X.shape[1] != self.n_qubits:
            raise ValueError(
                f"X has {X.shape[1]} feature(s) but this projector is {self.n_qubits} wide."
            )
        if self.data_map_func is None:
            return 2.0 * X
        phi = np.vectorize(lambda v: float(self.data_map_func(np.array([v]))))
        return 2.0 * phi(X)

    def project(self, X, progress_every=None, n_jobs=1):
        """``(n_rows, 3, n_qubits)`` for the default pool, ``(n_rows, n_obs)`` otherwise.

        Vectorised and cheap, so ``progress_every`` and ``n_jobs`` are accepted for the
        shared signature and ignored.
        """
        theta = self._angles(X)
        basis = {p: f(theta) for p, f in FOURIER_BASIS.items()}   # each (n_rows, n)
        if self._default_layout:
            return np.stack([basis["X"], basis["Y"], basis["Z"]], axis=1)
        cols = []
        for pauli, qubits in self.observables:
            col = np.ones(len(theta))
            for p, q in zip(pauli, qubits):
                if p != "I":
                    col = col * basis[p][:, q]
            cols.append(col)
        return np.stack(cols, axis=1)

    def project_row(self, x):
        """One row, shaped as :meth:`project` shapes each of its rows."""
        return self.project(np.asarray(x, dtype=float).reshape(1, -1))[0]

    def fidelity_estimate(self):
        """``None`` -- nothing is simulated, so nothing can be truncated."""
        return None

    def observed_max_bond(self):
        """``None`` -- there is no state, hence no bond dimension."""
        return None


def make_projector(n_qubits, encoding="ZZ", reps=1, entanglement="linear",
                   backend="auto", max_bond=None, data_map_func=None,
                   observables=None, extra_circuit=None):
    """Build a projector, choosing the backend from measurements unless told otherwise.

    Args:
        n_qubits (int): number of features; also of qubits, except that
            ``encoding='heisenberg'`` builds ``n_qubits + 1`` (its rows are then
            ``(3, n_qubits + 1)``).
        encoding (str): ``'Z'``, ``'ZZ'``, ``'P'`` or ``'heisenberg'``. The Heisenberg
            chain runs on ``'statevector'`` and ``'aer_mps'`` only; ``"auto"`` gives it
            ``'aer_mps'``, which is exact for it at any width (bond dimension at most
            ``2**reps``: each Trotter step is a staircase of nearest-neighbour gates).
        reps (int): feature-map repetitions (Trotter steps for 'heisenberg').
        entanglement (str): entanglement pattern.
        backend (str): ``"auto"`` (the default) defers to :func:`choose_backend`, or
            name one of :data:`SUPPORTED_BACKENDS` explicitly.
        max_bond (int or None): bond-dimension cap for the MPS backends. Leave at
            ``None`` (exact) unless you are deliberately trading accuracy for speed;
            then check ``fidelity_estimate()``, which is the only signal that the
            features became approximate.
        data_map_func (callable, optional): passed through to the feature map. The
            projected-kernel paths use
            :func:`qbiocode.utils.qutils.unit_coefficient_data_map`; omitting it
            silently produces different features from those pipelines.
        observables (iterable or None): ``(pauli, qubits)`` specs to measure, from
            :func:`qbiocode.utils.qelm_features.qelm_observables`. ``None`` (the
            default) measures the ``3n`` single-qubit Paulis and returns the
            ``(n_rows, 3, n_qubits)`` layout ``compute_pqk``/``compute_qpl`` save; an
            explicit pool returns ``(n_rows, len(observables))``.
        extra_circuit (QuantumCircuit or None): a fully-bound circuit composed after
            the feature map, e.g.
            :func:`qbiocode.utils.qelm_features.qelm_reservoir`. ``None`` (the default)
            appends nothing.

    Returns:
        A projector exposing ``project_row``, ``project``, ``fidelity_estimate`` and
        ``observed_max_bond``.

    Raises:
        ValueError: if ``backend`` is not ``"auto"`` or a supported name.

    Note:
        ``choose_backend`` is driven by the FEATURE MAP's ``entanglement`` and ``reps``
        and knows nothing about ``extra_circuit``. A reservoir built by
        ``qelm_reservoir`` is nearest-neighbour by construction, so a bounded pattern
        stays bounded and the routing holds; a caller passing some other circuit should
        name ``backend`` explicitly rather than trust ``"auto"``.
    """
    heisenberg = encoding in qutils.EXTRA_QUBIT_FEATURE_MAPS
    if backend == "auto":
        backend = ("aer_mps" if heisenberg
                   else choose_backend(n_qubits, entanglement=entanglement, reps=reps))
    if heisenberg and backend in ("quimb_mps", "quimb_permmps", "quimb_exact"):
        raise ValueError(
            f"encoding={encoding!r} runs on 'statevector' or 'aer_mps', not {backend!r}: "
            f"the quimb projector builds one qubit per feature. 'aer_mps' is exact for it "
            f"at any width."
        )
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported backend {backend!r}. Expected 'auto' or one of "
            f"{SUPPORTED_BACKENDS}."
        )

    # Refuse rather than ignore. `max_bond` is a bond-dimension cap, which only the two
    # truncating MPS backends have; the dense statevector and the exact contraction have
    # no bond dimension at all. Silently dropping it would let a caller believe they had
    # requested an approximation and were measuring its cost, when they were measuring
    # the exact computation -- the same failure mode as a stale cache.
    if backend == "fourier":
        # The twin reproduces ONE circuit: the unentangled 'Z' map at reps=1 (entanglement
        # is inert there, as it is for ZFeatureMap). Any other encoding or depth would be
        # silently replaced by that circuit's features -- a control that claims to pair
        # with a ZZ or reps-4 trial while computing something else.
        if encoding != "Z" or reps != 1:
            raise ValueError(
                f"the 'fourier' backend reproduces only encoding='Z' at reps=1; got "
                f"encoding={encoding!r}, reps={reps!r}. Restrict the search space to "
                f"encoding ['Z'] and reps [1], or use a quantum backend."
            )
        if max_bond is not None:
            raise ValueError(
                f"max_bond={max_bond!r} caps an MPS bond dimension; the 'fourier' backend "
                f"simulates no state and has none. Drop max_bond."
            )
        if extra_circuit is not None:
            raise ValueError(
                "extra_circuit is a quantum reservoir composed after the feature map; the "
                "'fourier' backend builds no circuit to compose it onto. Use a quantum "
                "backend for a QELM."
            )
        return FourierFeatureProjector(n_qubits, data_map_func=data_map_func,
                                       observables=observables)

    if max_bond is not None and backend in ("statevector", "quimb_exact"):
        raise ValueError(
            f"max_bond={max_bond!r} caps an MPS bond dimension, which the {backend!r} "
            f"backend does not have ({'a dense statevector stores all amplitudes' if backend == 'statevector' else 'exact contraction performs no truncation'}). "
            f"Drop max_bond, or choose 'quimb_mps'/'quimb_permmps'/'aer_mps'."
        )

    common = dict(n_qubits=n_qubits, encoding=encoding, reps=reps,
                  entanglement=entanglement, data_map_func=data_map_func,
                  observables=observables, extra_circuit=extra_circuit)

    if backend == "statevector":
        return StatevectorFeatureMapProjector(**common)
    if backend == "aer_mps":
        return AerMPSFeatureMapProjector(max_bond=max_bond, **common)

    simulator = {"quimb_mps": "mps", "quimb_permmps": "permmps",
                 "quimb_exact": "exact"}[backend]
    return MPSFeatureMapProjector(max_bond=max_bond, simulator=simulator, **common)
