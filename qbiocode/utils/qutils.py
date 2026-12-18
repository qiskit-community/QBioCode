from qiskit_ibm_runtime.qiskit_runtime_service import QiskitRuntimeService


import hashlib
import logging
import math
import os
import re
from functools import reduce

import numpy as np
import pandas as pd
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary as sel
from qiskit.circuit.library import (
    EfficientSU2,
    PauliFeatureMap,
    RealAmplitudes,
    TwoLocal,
    XGate,
    YGate,
    ZFeatureMap,
    ZZFeatureMap,
)
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_algorithms.optimizers import COBYLA, L_BFGS_B, NFT, SPSA, GradientDescent, spsa
from qiskit_ibm_runtime import EstimatorOptions
from qiskit_ibm_runtime import EstimatorV2 as Estimator
from qiskit_ibm_runtime import SamplerOptions
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit_ibm_runtime import Session
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2 as AerEstimatorV2
from qiskit_aer.primitives import SamplerV2 as AerSamplerV2

from qbiocode.utils.ibm_account import instantiate_runtime_service


def dataset_fingerprint(*arrays):
    """A short content digest of the arrays a cached projection was computed from.

    The projection caches in :mod:`qbiocode.learning.compute_pqk` and
    :mod:`qbiocode.learning.compute_qpl` name the feature map and the dataset's
    ``data_key``, then validate a loaded file's row count and feature width. None of
    that separates two datasets -- or two folds of one dataset -- that share a key and
    a shape, and that is the common case rather than the exotic one: a k-fold manifest
    gives every fold the same width and train sizes differing by at most one row, while
    ``data_key`` carries no fold index at all. Hashing the bytes the projection was
    actually computed from closes the hole: different data, different file name, no
    silent reuse.

    ``float64`` and a contiguous copy make the digest independent of the caller's dtype
    and memory layout, so an array and a view of it fingerprint alike. The shape is
    folded in as well, so two datasets cannot collide by holding the same values in a
    different arrangement.

    Args:
        *arrays: the arrays whose contents the projection depends on, in a fixed order
            (``X_train`` then ``X_test`` at both call sites).

    Returns:
        str: the first 16 hex characters of the SHA-256 digest -- short enough to keep
        the cache filename bounded, wide enough that a collision is not a practical
        concern.
    """
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
        digest.update(repr(contiguous.shape).encode())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()[:16]


#: Config-facing ``backend`` spellings, each mapping to (internal name, pinned
#: ``sim_method``).
#:
#: The three names a config should use are ``'statevector_simulator'``,
#: ``'mps_simulator'`` and an ``'ibm_*'`` device name. The first two exist because
#: selecting MPS used to need TWO keys agreeing with each other -- ``backend:
#: 'simulator_aer'`` *and* ``sim_method: 'matrix_product_state'`` -- and
#: ``sim_method`` is not a key in the shipped config, so it had to be injected on
#: the command line with hydra's ``+sim_method=...``. A config that asked for
#: ``simulator_aer`` and omitted it silently got ``method='automatic'``, which for a
#: feature map resolves to statevector: the opposite of what was asked for, with no
#: error and no log line. One name that pins both removes that failure mode.
#:
#: The legacy spellings stay accepted so existing configs and notebooks keep working;
#: ``'simulator_aer'`` alone still honours an explicit ``sim_method``.
BACKEND_ALIASES = {
    # None, not "statevector": the ``simulator`` branch builds Qiskit's reference
    # primitives and never reads ``sim_method``, so pinning one here would advertise a
    # knob that has no effect on this path.
    "statevector_simulator": ("simulator", None),
    "mps_simulator": ("simulator_aer", "matrix_product_state"),
    "simulator": ("simulator", None),
    "simulator_aer": ("simulator_aer", None),
}


def normalize_backend(args):
    """Resolve a config's ``backend`` alias to the internal name and ``sim_method``.

    Returns a shallow copy; the caller's mapping is never mutated, because ``args``
    here is the whole run config and several callers hold it across models.

    An ``'ibm_*'`` name is passed through untouched -- those are device names, not
    aliases, and ``sim_method`` is meaningful for them only in the ``noisy_*`` branch,
    which reads it itself.

    Args:
        args (Mapping): The run config. Only ``backend`` and ``sim_method`` are read.

    Returns:
        dict: A copy with ``backend`` set to the internal name and, where the alias
        pins one, ``sim_method`` set to match.

    Raises:
        ValueError: If ``backend`` is not a known alias and not an ``'ibm_*'`` name, or
            if an alias that pins ``sim_method`` is contradicted by an explicit one.
            Contradiction is an error rather than a precedence rule because either
            silent winner is a run whose simulator is not the one the config names.
    """
    out = dict(args)
    name = out.get("backend")
    if not isinstance(name, str):
        raise ValueError(
            f"backend must be a string naming a simulator or an IBM device; got "
            f"{name!r}. Accepted: {sorted(BACKEND_ALIASES)} or an 'ibm_*' device."
        )
    if "ibm" in name:
        return out
    if name not in BACKEND_ALIASES:
        raise ValueError(
            f"Unknown backend {name!r}. Accepted simulator names are "
            f"{sorted(BACKEND_ALIASES)}, or an 'ibm_*' device name. "
            f"'statevector_simulator' is exact and reproducible; 'mps_simulator' is "
            f"Aer's matrix-product-state method, which is exact only while the "
            f"circuit's entanglement stays bounded (see SUPPORTED_SIM_METHODS)."
        )
    internal, pinned = BACKEND_ALIASES[name]
    out["backend"] = internal
    if pinned is not None:
        explicit = args.get("sim_method")
        if explicit is not None and explicit != pinned:
            raise ValueError(
                f"backend={name!r} pins sim_method={pinned!r}, but the config also "
                f"sets sim_method={explicit!r}. Remove one: backend "
                f"'statevector_simulator'/'mps_simulator' already names the "
                f"simulation method, and 'simulator_aer' is the spelling that takes "
                f"an explicit sim_method."
            )
        out["sim_method"] = pinned
    return out


def get_backend_session(args: dict, primitive: str, num_qubits: int):
    """
    This function to get the backend and session for the specified primitive.

    Args:
        args (dict): Dictionary containing backend and other parameters.
        primitive (str): The type of primitive to instantiate ('sampler' or 'estimator').
        num_qubits (int): Number of qubits for the backend.

    Returns:
        backend: The backend instance.
        session: The session instance.
        prim: The instantiated primitive (Sampler or Estimator).
    """
    # Accepts the config-facing aliases too, so a notebook calling this directly behaves
    # the same as a qprofiler run. qprofiler normalises once at config load; doing it
    # again here is idempotent.
    args = normalize_backend(args)

    backend = None
    session = None
    prim = None

    # Checked here rather than left to a bare ``KeyError: 'seed'`` several frames
    # into a notebook: these keys are the caller's contract, and the message has
    # to name which one is missing and what it is for.
    required = ["backend"]
    if args.get("backend") in ("simulator", "simulator_aer"):
        required.append("seed")
        if primitive != "estimator":
            required.append("shots")
    missing = [key for key in required if key not in args]
    if missing:
        raise ValueError(
            f"args is missing the required key(s) {missing} for the "
            f"{args.get('backend')!r} backend with the {primitive!r} primitive. "
            f"'backend' selects where circuits run ('simulator', 'simulator_aer', "
            f"or an 'ibm_*' device), 'seed' seeds the statevector primitive so "
            f"runs are reproducible, and 'shots' sets the sampler's shot count. "
            f"Got keys: {sorted(args)}."
        )

    if args["backend"] == "simulator":

        if primitive == "estimator":
            # Estimator primitive
            prim = StatevectorEstimator(seed=args["seed"])
        else:
            prim = StatevectorSampler(seed=args["seed"], default_shots=args["shots"])
    elif args["backend"] == "simulator_aer":
        # Purely LOCAL Aer simulation. Two bugs used to make this branch unreachable:
        #
        #   * it called ``AerSimulator.from_backend(method=...)`` with no backend, and
        #     ``from_backend(backend, **options)`` needs one -- so every use raised
        #     ``TypeError: missing 1 required positional argument: 'backend'``. There is
        #     no backend to copy here: a plain local simulator is ``AerSimulator(...)``,
        #     and ``from_backend`` exists to clone a *device's* noise model, which is
        #     what the ``noisy_*`` branch below legitimately does.
        #   * it went through ``instantiate_runtime_service`` first, so a local,
        #     noiseless simulation demanded IBM Quantum credentials.
        #
        # Between them, the documented way to select a simulation method -- and therefore
        # the only route to MPS simulation for qsvc/vqc/qnn -- could not run at all.
        method = args.get("sim_method", "automatic")
        if method not in SUPPORTED_SIM_METHODS:
            raise ValueError(
                f"Unsupported sim_method {method!r} for backend 'simulator_aer'. "
                f"Expected one of {SUPPORTED_SIM_METHODS}. Use "
                f"'matrix_product_state' to simulate feature maps wider than the ~30 "
                f"qubits a statevector can hold."
            )
        backend = AerSimulator(method=method)
        # No Session: a Session belongs to the runtime service and cannot wrap a local
        # backend. Aer's own primitives run the circuits in-process instead.
        backend_options = {"backend_options": {"method": method}}
        if primitive == "estimator":
            # Aer's EstimatorV2 is exact and deterministic when driven directly -- five
            # repeats of one pub agree to 0.0e+00 and match StatevectorEstimator to
            # 2e-17, with options.default_precision == 0.0 so no sampling noise is
            # added. This branch used to warn that `qnn` on it was nonetheless not
            # reproducible (forward() on identical inputs spread by ~3e-2). That was
            # root-caused to EstimatorQNN's own default_precision=0.015625, which it
            # passes as the precision of every run: a V2 estimator honours a non-zero
            # precision by adding Gaussian noise of that standard deviation, and Aer's
            # draws it unseeded. compute_qnn now builds its EstimatorQNN with
            # default_precision=0.0, and two seeded runs on Aer MPS then give identical
            # scores -- equal to the 'simulator' ones. Any other caller that drives this
            # primitive through EstimatorQNN must do the same.
            prim = AerEstimatorV2(options=backend_options)
        else:
            prim = AerSamplerV2(
                default_shots=args["shots"], seed=args["seed"], options=backend_options
            )
    elif "ibm" in args["backend"]:
        service: QiskitRuntimeService = instantiate_runtime_service(args)
        if "noisy" in args["backend"]:
            noisy_backend_name = re.sub("noisy_", "", args["backend"])
            backend = AerSimulator.from_backend(service.backend(name=noisy_backend_name), method = args['sim_method'])
        else:
            if args["backend"] == "ibm_least":
                backend = service.least_busy(
                    simulator=False, operational=True, min_num_qubits=num_qubits
                )
            else:
                backend = service.backend(name=args["backend"])

        session = Session(backend=backend)

        if primitive == "sampler":
            prim = get_sampler(mode=session, shots=args["shots"])
        else:
            prim = get_estimator(mode=session, shots=args["shots"], resil_level=args["resil_level"])
    return backend, session, prim


def transpile_circuit(circuit, opt_level, backend, initial_layout, PT=False, dd_sequence="XpXm"):
    """
    This function transpiles the given quantum circuit based on the optimization level and backend.

    Args:
        circuit (QuantumCircuit): The quantum circuit to be transpiled.
        opt_level (int or str): Optimization level for transpilation.
        backend (Backend): The backend to which the circuit will be transpiled.
        initial_layout (Layout): Initial layout for the transpilation.
        PT (bool): Whether to apply pulse twirling. Defaults to False.
        dd_sequence (str): Sequence for dynamical decoupling. Defaults to 'XpXm'.

    Returns:
        t_qc (QuantumCircuit): The transpiled quantum circuit.
    """
    if str(opt_level) == "AI":
        # IBM Transpiler 0.18 imports torch. Keep it out of package initialization
        # so QBioCode can establish its OpenMP import order before torch loads.
        from qiskit_ibm_transpiler.transpiler_service import TranspilerService

        pm = TranspilerService(
            backend_name=backend,
            ai="true",
            optimization_level=3,
        )
    else:
        pm = generate_preset_pass_manager(
            optimization_level=opt_level,
            backend=backend,
            seed_transpiler=42,
            initial_layout=initial_layout,
        )
    t_qc = pm.run(circuit)

    return t_qc


def get_observable(circuit, backend):
    observable = SparsePauliOp.from_list([("Z" * circuit.num_qubits, 1)])
    # observable = SparsePauliOp.from_list([("Z" + "I" * (int(circuit.num_qubits) - 1), 0.5)])
    if "ibm" in backend.name:
        observable = observable.apply_layout(circuit.layout)  # , num_qubits=backend.num_qubits)
    return observable


def get_sampler(
    mode=None,
    shots=1024,
    dd=True,
    dd_seq="XpXm",
    PT=True,
):
    """
    This function creates a Sampler instance with specified options.

    Args:
        mode (Session): The session mode for the sampler.
        shots (int): Number of shots for sampling.
        dd (bool): Whether to enable dynamical decoupling.
        dd_seq (str): Sequence type for dynamical decoupling.
        PT (bool): Whether to enable pulse twirling.

    Returns:
        Sampler: An instance of the Sampler with the specified options.
    """

    sampler_options = SamplerOptions()

    ## ERROR SUPPRESSION TESTING ###
    sampler_options.default_shots = shots
    if dd:
        sampler_options.dynamical_decoupling.enable = dd
        sampler_options.dynamical_decoupling.sequence_type = dd_seq
        sampler_options.dynamical_decoupling.extra_slack_distribution = "middle"
        sampler_options.dynamical_decoupling.scheduling_method = "alap"
    if PT:
        sampler_options.twirling.enable_gates = True
        sampler_options.twirling.enable_measure = False
        sampler_options.twirling.num_randomizations = "auto"
        sampler_options.twirling.shots_per_randomization = "auto"
        sampler_options.twirling.strategy = "active-accum"  ### TRY VARYING THIS ###

    sampler = Sampler(mode=mode, options=sampler_options)

    return sampler


def get_estimator(
    mode=None,
    shots=1024,
    resil_level=2,
    dd=True,
    dd_seq="XpXm",
    PT=True,
):
    """
    This function creates an Estimator instance with specified options.

    Args:
        mode (Session): The session mode for the estimator.
        shots (int): Number of shots for estimation.
        resil_level (int): Resilience level for error suppression.
        dd (bool): Whether to enable dynamical decoupling.
        dd_seq (str): Sequence type for dynamical decoupling.
        PT (bool): Whether to enable pulse twirling.
    Returns:
        Estimator: An instance of the Estimator with the specified options.
    """

    experimental_opts = {}
    # experimental_opts["execution_path"] = "gen3-turbo"

    estimator_options = EstimatorOptions(experimental=experimental_opts)

    ## ERROR SUPPRESSION TESTING ###
    estimator_options.default_shots = shots
    estimator_options.resilience_level = resil_level
    if dd:
        estimator_options.dynamical_decoupling.enable = dd
        estimator_options.dynamical_decoupling.sequence_type = dd_seq
        estimator_options.dynamical_decoupling.extra_slack_distribution = "middle"
        estimator_options.dynamical_decoupling.scheduling_method = "alap"
    if PT:
        estimator_options.twirling.enable_gates = True
        estimator_options.twirling.enable_measure = False
        estimator_options.twirling.num_randomizations = "auto"
        estimator_options.twirling.shots_per_randomization = "auto"
        estimator_options.twirling.strategy = "active-accum"  ### TRY VARYING THIS ###

    estimator = Estimator(mode=mode, options=estimator_options)
    return estimator


def get_ansatz(ansatz_type, feat_dimension, reps=1, entanglement="linear"):
    """
    This function returns an ansatz based on the specified type and parameters.
    It supports 'esu2', 'amp', and 'twolocal' ansatz types, constructing it using the specified feature dimension,
    number of repetitions, and entanglement type.

    Args:
        ansatz_type (str): Type of the ansatz ('esu2', 'amp', or 'twolocal').
        feat_dimension (int): Number of qubits for the ansatz.
        reps (int): Number of repetitions for the ansatz.
        entanglement (str): Type of entanglement for the ansatz.
    Returns:
        ansatz: An instance of the specified ansatz type.
    """
    if ansatz_type == "esu2":
        ansatz = EfficientSU2(feat_dimension, ["ry", "rz"], entanglement, reps=reps)
    elif ansatz_type == "amp":
        ansatz = RealAmplitudes(num_qubits=feat_dimension, reps=reps)
    elif ansatz_type == "twolocal":
        ansatz = TwoLocal(feat_dimension, ["ry", "rz"], "cz", entanglement, reps=reps)
    return ansatz


#: Local simulation methods ``args['sim_method']`` may name with
#: ``backend: 'simulator_aer'``. These reach **every** quantum model -- qsvc, vqc, qnn,
#: pqk and qpl -- because all five obtain their primitive from
#: :func:`get_backend_session`, so the choice of simulator is made in one place and is
#: independent of which primitive a given model needs.
#:
#: ``'matrix_product_state'`` is the one worth knowing about: the default statevector
#: methods store all ``2**n`` amplitudes, so they exhaust memory near 30 qubits, and one
#: feature is one qubit. An MPS is linear in qubit count whenever the circuit's
#: entanglement stays bounded, which for these feature maps means any ``entanglement``
#: other than ``'full'``. See ``docs/source/apps/config.md``.
#:
#: Note that ``pqk``/``qpl`` have a second, more direct route -- ``projection_backend``,
#: which bypasses the primitive entirely because those two models need only per-qubit
#: Pauli expectation values. ``sim_method`` is the route that works for all five.
SUPPORTED_SIM_METHODS = (
    "automatic",
    "statevector",
    "matrix_product_state",
    "density_matrix",
    "stabilizer",
    "extended_stabilizer",
    "tensor_network",
)

#: Feature-map names accepted by :func:`get_feature_map`, in the spelling the
#: config files use. Exported so callers can validate at their own boundary --
#: e.g. :func:`qbiocode.learning.compute_pqk.compute_pqk` rejects a mistyped
#: ``encoding`` before it creates directories or reads a projection cache.
#:
#: Note that ``'P'`` is not a third encoding in this codebase: ``get_feature_map``
#: builds it as ``PauliFeatureMap`` with qiskit's default ``paulis=['Z', 'ZZ']``,
#: which is gate-for-gate the ``ZZFeatureMap``. Results labelled 'P' are ZZ results.
#: The name is kept so existing configs and caches stay valid.
SUPPORTED_FEATURE_MAPS = ("Z", "ZZ", "P", "heisenberg")

#: Feature maps that put ``n`` features on ``n + 1`` qubits. Only the projection arms
#: (``compute_qpl``, ``compute_pqk`` through :mod:`qbiocode.utils.projection`) read the
#: circuit width from the circuit; every other arm assumes one qubit per feature and
#: refuses these through :func:`require_one_qubit_per_feature`.
EXTRA_QUBIT_FEATURE_MAPS = ("heisenberg",)

#: Heisenberg embedding constants, as qml-benchmarks' ``ProjectedQuantumKernel``
#: (Bowles et al. 2024) sets them by default: total evolution time ``t = 1/3`` per
#: unit of chain length, and the seed of the fixed random product state. ``reps``
#: is the number of Trotter steps and ``bandwidth`` multiplies ``t``.
HEISENBERG_TIME = 1.0 / 3.0
HEISENBERG_SEED = 42


def feature_map_width(feature_map, feat_dimension):
    """Number of qubits ``get_feature_map(feature_map, feat_dimension)`` builds.

    ``feat_dimension`` for the Pauli maps, ``feat_dimension + 1`` for the
    Heisenberg chain (one bond per feature). Lets a caller size observables and
    check cached widths before it builds a circuit.
    """
    return int(feat_dimension) + (1 if feature_map in EXTRA_QUBIT_FEATURE_MAPS else 0)


def require_one_qubit_per_feature(feature_map, who):
    """Refuse an ``n + 1``-qubit map in an arm that assumes one qubit per feature."""
    if feature_map in EXTRA_QUBIT_FEATURE_MAPS:
        raise ValueError(
            f"encoding={feature_map!r} puts n features on n + 1 qubits, and {who} "
            f"assumes one qubit per feature. It is implemented for the projection arms "
            f"(qpl, pqk) with a projection_backend; use 'Z', 'ZZ' or 'P' here."
        )


def heisenberg_feature_map(feat_dimension, reps=1, time=HEISENBERG_TIME,
                           seed=HEISENBERG_SEED, parameter_prefix="x"):
    """Hamiltonian-evolution embedding: Trotterised Heisenberg chain, one bond per feature.

    The embedding of Huang et al., *Power of data in quantum machine learning*
    (Nat. Commun. 12, 2631, 2021; their E3), in the form qml-benchmarks implements it
    for its ``ProjectedQuantumKernel`` (Bowles, Ahmed, Schuld 2024). ``n`` features
    drive an open chain of ``n + 1`` qubits:

    .. math::

        |\\psi(x)\\rangle = \\Big[\\prod_{j=0}^{n-1}
            e^{-i \\tau x_j (X_j X_{j+1} + Y_j Y_{j+1} + Z_j Z_{j+1}) / 2}\\Big]^{T}
            \\bigotimes_q R_Z(a_{q2}) R_Y(a_{q1}) R_Z(a_{q0}) |0\\rangle,
        \\qquad \\tau = t \\, n / T,

    i.e. ``T`` first-order Trotter steps of evolution under
    :math:`H(x) = \\sum_j x_j (XX + YY + ZZ)_{j,j+1}` for total time :math:`t\\,n`
    (qml-benchmarks' ``evol_time = t / trotter_steps * (n_qubits - 1)``), from a fixed
    random product state, :math:`a \\sim U(0, 2\\pi)^{(n+1) \\times 3}` drawn with
    ``numpy.random.default_rng(seed)``. Within a step the bonds act in order
    ``j = 0 .. n-1``; on one bond XX, YY and ZZ commute, so their order does not matter.
    Gate conventions match: qiskit's ``RXXGate(th) = exp(-i th XX / 2)`` is
    PennyLane's ``IsingXX(th)``.

    qml-benchmarks feeds the map inputs MinMax-scaled to :math:`[-\\pi/2, \\pi/2]`;
    ``compute_qpl``/``compute_pqk`` do that with ``input_range``, fitted on the rows
    a stage trains on. Their ``bandwidth`` then multiplies ``x``, which is the same as
    multiplying ``t``: ``bandwidth = 1`` is the reference default ``t = 1/3``, and
    ``bandwidth = 3 t'`` is a reference run at time ``t'``.

    Cost on a matrix-product state: each Trotter step crosses every cut of the chain
    with exactly one two-qubit unitary (operator Schmidt rank at most 4), so the bond
    dimension is at most ``min(4**T, 2**(n/2))`` -- 4, 16, 64, 256, 1024 for
    ``T = 1..5``. Exact at any width, but ``T >= 4`` is expensive past ~20 qubits.

    Args:
        feat_dimension (int): number of features ``n``; the circuit has ``n + 1`` qubits.
        reps (int): Trotter steps ``T``.
        time (float): ``t``, the total evolution time per unit of chain length.
        seed (int): seed of the fixed initial product state. Fixed, not drawn per run:
            it is part of the feature map, like the choice of gates.
        parameter_prefix (str): name of the ``ParameterVector`` of inputs.

    Returns:
        QuantumCircuit: ``n + 1`` qubits, ``n`` parameters, native ``rxx``/``ryy``/``rzz``.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    n = int(feat_dimension)
    n_qubits = n + 1
    x = ParameterVector(parameter_prefix, n)
    circuit = QuantumCircuit(n_qubits, name=f"Heisenberg(T={reps})")
    angles = np.random.default_rng(seed).uniform(size=(n_qubits, 3)) * 2 * np.pi
    for q, (a0, a1, a2) in enumerate(angles):
        circuit.rz(a0, q)
        circuit.ry(a1, q)
        circuit.rz(a2, q)
    tau = time * n / reps
    for _ in range(reps):
        for j in range(n):
            circuit.rxx(tau * x[j], j, j + 1)
            circuit.ryy(tau * x[j], j, j + 1)
            circuit.rzz(tau * x[j], j, j + 1)
    return circuit

#: Entanglement patterns accepted by qiskit's ZZ/Pauli feature maps. Validated
#: because qiskit itself reports an unknown pattern as
#: "Something went wrong in Rust space", which names neither the parameter nor
#: the value. A callable or an explicit index list is also valid and is passed
#: through to qiskit unchecked.
SUPPORTED_ENTANGLEMENTS = ("full", "linear", "reverse_linear", "pairwise", "circular", "sca")

#: Optimizer names accepted by :func:`get_optimizer`.
SUPPORTED_OPTIMIZERS = ("SPSA", "COBYLA", "GradientDescent", "L_BFGS_B")


def unit_coefficient_data_map(x):
    """
    Map a row of features to the rotation angle of a feature-map gate.

    This is the ``data_map_func`` used by the projected-quantum-kernel paths. It
    divides by two at every step so that every multiplicative factor of a data
    feature inside a single-qubit gate is 1.0, rather than qiskit's default
    ``prod(pi - x_i)``.

    Args:
        x: one row of features -- either numeric, or a symbolic
            ``ParameterVector``. Qiskit calls a data map with *both*: with
            symbolic parameters when it builds the feature-map circuit
            (``PauliFeatureMap.pauli_block`` passes a ``ParameterVector``), and
            with numeric values only if a caller evaluates the map directly.

    Returns:
        The mapped angle: a ``float`` for numeric input, or the unevaluated
        ``ParameterExpression`` for symbolic input.

    Notes:
        Narrowing the symbolic case with ``float()`` raises
        ``TypeError: Parameter expression with unbound parameters ... is not
        numeric`` and makes every ``data_map=True`` feature map unbuildable, so
        the symbolic expression is returned untouched for qiskit to bind later.
    """
    coeff = x[0] / 2 if len(x) == 1 else reduce(lambda m, n: (m * n) / 2, x)
    try:
        return float(coeff)
    except (TypeError, ValueError):
        return coeff


def get_feature_map(feature_map, feat_dimension, reps=1, entanglement="linear", data_map_func=None):
    """
    This function returns a feature map based on the specified type and parameters.
    It supports 'Z', 'ZZ', 'P' and 'heisenberg' feature maps, constructing it using the
    specified feature dimension, number of repetitions, entanglement type, and data
    mapping function.

    Args:
        feature_map (str): Type of the feature map ('Z', 'ZZ', 'P' or 'heisenberg';
            see heisenberg_feature_map, which uses n + 1 qubits).
        feat_dimension (int): Number of features: also the number of qubits, except
            for 'heisenberg', which builds one more.
        reps (int): Number of repetitions for the feature map.
        entanglement (str): Type of entanglement for the feature map.
        data_map_func (callable, optional): Function to map data to the feature map parameters.

    Returns:
        feature_map: An instance of the specified feature map type.
        feat_dimension (int): The number of qubits in the feature map.

    Raises:
        ValueError: if ``feature_map`` is not one of ``'Z'``, ``'ZZ'``, ``'P'``, ``'heisenberg'``,
            or if ``feat_dimension``/``reps`` is not a positive integer.
    """
    # Validated here rather than left to the if/elif chain: an unrecognized name
    # used to fall through every branch and return the *input string* as the
    # feature map, which then failed several frames later with
    # "'str' object has no attribute 'num_qubits'" -- a message that says nothing
    # about the actual mistake, a mistyped encoding.
    if feature_map not in SUPPORTED_FEATURE_MAPS:
        raise ValueError(
            f"Unsupported feature_map {feature_map!r}. Expected one of "
            f"{SUPPORTED_FEATURE_MAPS} (case-sensitive): 'Z' for ZFeatureMap, "
            f"'ZZ' for ZZFeatureMap, 'P' for PauliFeatureMap (identical to ZZ), "
            f"'heisenberg' for the Hamiltonian-evolution chain on n + 1 qubits."
        )
    if isinstance(entanglement, str) and entanglement not in SUPPORTED_ENTANGLEMENTS:
        raise ValueError(
            f"Unsupported entanglement {entanglement!r}. Expected one of "
            f"{SUPPORTED_ENTANGLEMENTS}, or a callable/index list passed straight "
            f"through to qiskit."
        )
    if not isinstance(feat_dimension, (int, np.integer)) or feat_dimension < 1:
        raise ValueError(
            f"feat_dimension is the number of qubits and must be a positive "
            f"integer; got {feat_dimension!r}."
        )
    if not isinstance(reps, (int, np.integer)) or reps < 1:
        raise ValueError(
            f"reps is the number of feature-map repetitions and must be a "
            f"positive integer; got {reps!r}."
        )

    # Get Feature Map
    if feature_map == "Z":
        feature_map = ZFeatureMap(
            feat_dimension, reps=reps, parameter_prefix="a", data_map_func=data_map_func
        )
    elif feature_map == "ZZ":
        feature_map = ZZFeatureMap(
            feature_dimension=feat_dimension,
            reps=reps,
            entanglement=entanglement,
            parameter_prefix="a",
            data_map_func=data_map_func,
        )
    elif feature_map == "P":
        feature_map = PauliFeatureMap(
            feature_dimension=feat_dimension,
            reps=reps,
            entanglement=entanglement,
            data_map_func=data_map_func,
        )
    elif feature_map == "heisenberg":
        # An open chain is the definition of this map, not a choice: a second pattern
        # would be a different Hamiltonian. `data_map_func` is not applicable -- each
        # bond's angle is linear in its own feature -- and is ignored, so the default
        # 'unit' map of the projection arms does not have to be switched off for it.
        if entanglement != "linear":
            raise ValueError(
                f"encoding='heisenberg' is an open nearest-neighbour chain; "
                f"entanglement must be 'linear', got {entanglement!r}."
            )
        feature_map = heisenberg_feature_map(feat_dimension, reps=reps)
        return feature_map, feature_map.num_qubits

    # print("The number of qubits is:", feature_map.num_qubits)
    # print("The number of parameters is:", feature_map.num_parameters)

    return feature_map, feat_dimension


def apply_bandwidth(bandwidth, *arrays):
    """Scale the inputs of a quantum feature map: ``x -> bandwidth * x``.

    A feature map turns each feature into a rotation angle (``P(2 x)`` per qubit for the
    qiskit maps), and QProfiler scales features to [0, 1]. Without this, every quantum
    kernel runs at one fixed angle range, while a classical RBF kernel tunes its gamma.
    ``bandwidth`` is that missing knob: features reach the map in [0, bandwidth], the
    ``B`` of the kernel_exps studies. There it moved a fidelity kernel by up to 0.26 F1,
    and its optimum depended on the encoding (about pi for Z, pi/32 for ZZ).

    Args:
        bandwidth (float): A positive, finite number. 1.0 is the unscaled map, and returns
            the arrays unchanged, so existing results and caches are untouched.
        *arrays: The feature matrices to scale (train, test, ...).

    Returns:
        tuple: The arrays, as numpy arrays, scaled by ``bandwidth``.

    Raises:
        ValueError: If ``bandwidth`` is not a positive finite number (a bool or a string
            included).
    """
    if isinstance(bandwidth, (bool, np.bool_)) or not isinstance(
            bandwidth, (int, float, np.integer, np.floating)) or not np.isfinite(bandwidth) \
            or bandwidth <= 0:
        raise ValueError(
            f"bandwidth scales the features before the feature map and must be a positive "
            f"finite number; got {bandwidth!r}."
        )
    if float(bandwidth) == 1.0:
        return tuple(np.asarray(a) for a in arrays)
    return tuple(np.asarray(a, dtype=float) * float(bandwidth) for a in arrays)


def resolve_input_range(input_range):
    """Validate an ``input_range`` setting: None, or two finite numbers ``lo < hi``.

    Returns:
        tuple or None: ``(lo, hi)`` as floats, or None.

    Raises:
        ValueError: if it is not None and not two finite numbers in increasing order.
    """
    if input_range is None:
        return None
    try:
        lo, hi = (float(v) for v in input_range)
    except (TypeError, ValueError):
        raise ValueError(
            f"input_range is the [lo, hi] the features are MinMax-scaled to before the "
            f"feature map, e.g. [-1.5708, 1.5708]; got {input_range!r}."
        ) from None
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise ValueError(f"input_range needs finite lo < hi; got {input_range!r}.")
    return lo, hi


def rescale_to_range(input_range, X_fit, *others):
    """MinMax-scale every column to ``input_range``, fitted on ``X_fit`` alone.

    The scale is learned from the rows the stage trains on and applied unchanged to
    the others, so held-out rows can fall outside ``input_range`` (they are not
    clipped). A column constant on ``X_fit`` maps to the middle of the range. With
    ``input_range=None`` the arrays come back unchanged, as numpy arrays.

    Used by the projection arms before ``bandwidth``: qml-benchmarks' Heisenberg
    kernel scales its inputs to ``[-pi/2, pi/2]``, and the embedded features this
    pipeline feeds the circuits (PCA/UMAP components) are not on any fixed scale.

    Args:
        input_range (tuple or None): ``(lo, hi)`` from :func:`resolve_input_range`.
        X_fit (array-like): the rows the scale is fitted on.
        *others (array-like): rows scaled with ``X_fit``'s scale.

    Returns:
        tuple: ``X_fit`` and ``others``, scaled.
    """
    arrays = (X_fit,) + others
    if input_range is None:
        return tuple(np.asarray(a) for a in arrays)
    lo, hi = input_range
    X_fit = np.asarray(X_fit, dtype=float)
    col_min = X_fit.min(axis=0)
    span = X_fit.max(axis=0) - col_min
    constant = span == 0
    scale = np.where(constant, 0.0, (hi - lo) / np.where(constant, 1.0, span))
    offset = np.where(constant, (lo + hi) / 2, lo)
    return tuple((np.asarray(a, dtype=float) - col_min) * scale + offset for a in arrays)


def get_optimizer(
    type="COBYLA", max_iter=100, learning_rate_a=None, perturbation_gamma=None, prior_iter=0
):
    """
    This function returns an optimizer based on the specified type and parameters.
    It supports 'SPSA', 'COBYLA', 'GradientDescent', and 'L_BFGS_B' optimizer types,
    constructing it using the specified maximum iterations, learning rate, perturbation gamma, and prior iterations.

    Args:
        type (str): Type of the optimizer ('SPSA', 'COBYLA', 'GradientDescent', or 'L_BFGS_B').
        max_iter (int): Maximum number of iterations for the optimizer.
        learning_rate_a (float, optional): Initial learning rate for SPSA.
        perturbation_gamma (float, optional): Perturbation gamma for SPSA.
        prior_iter (int): Number of prior iterations to consider.

    Returns:
        optimizer: An instance of the specified optimizer type.

    Raises:
        ValueError: if ``type`` is not one of ``'SPSA'``, ``'COBYLA'``,
            ``'GradientDescent'``, ``'L_BFGS_B'``, or if ``max_iter`` is not a
            positive integer.
    """
    # Validated up front: an unrecognized name previously left `optimizer`
    # unbound and surfaced as "cannot access local variable 'optimizer'", which
    # points at this function's internals rather than at the caller's typo.
    if type not in SUPPORTED_OPTIMIZERS:
        raise ValueError(
            f"Unsupported optimizer {type!r}. Expected one of "
            f"{SUPPORTED_OPTIMIZERS} (case-sensitive)."
        )
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError(
            f"max_iter must be a positive integer number of optimizer "
            f"iterations; got {max_iter!r}."
        )

    if type == "SPSA":
        if (learning_rate_a != None) & (perturbation_gamma != None):
            # set up the power series
            def learning_rate():
                return spsa.powerseries(learning_rate_a, 0.602, 0)

            gen = learning_rate()
            learning_rates = np.array([next(gen) for _ in range(max_iter + prior_iter)])
            learning_rates = learning_rates[prior_iter : (max_iter + prior_iter)]

            def perturbation():
                return spsa.powerseries(0.2, perturbation_gamma)

            gen = perturbation()
            perturbations = np.array([next(gen) for _ in range(max_iter + prior_iter)])
            perturbations = perturbations[prior_iter : (max_iter + prior_iter)]

            optimizer = SPSA(
                maxiter=max_iter, learning_rate=learning_rates, perturbation=perturbations
            )
        else:
            optimizer = SPSA(maxiter=max_iter)
    elif type == "COBYLA":
        optimizer = COBYLA(maxiter=max_iter)
    elif type == "GradientDescent":
        optimizer = GradientDescent(maxiter=max_iter)
    elif type == "L_BFGS_B":
        # `=`, not `==`. This was a comparison, so the branch built an optimizer,
        # discarded it, and left `optimizer` unbound -- every request for
        # L_BFGS_B (an option both compute_vqc and compute_qnn advertise in their
        # Literal type hints) raised UnboundLocalError instead of running.
        optimizer = L_BFGS_B(maxiter=max_iter)

    return optimizer



def retrieve_probabilities(counts: dict) -> list:
    """
    Extract probability predictions from measurement counts.
    
    Converts raw measurement counts from quantum circuit execution into
    probability predictions for binary classification. Handles edge cases
    where only one outcome is observed.
    
    Parameters
    ----------
    counts : dict
        Measurement counts with keys '0' and/or '1'
        Example: {'0': 4123, '1': 4069}
    
    Returns
    -------
    list of float
        [p0, p1] where p0 is probability of class 0 and p1 is probability
        of class 1. Always sums to 1.0.
    
    Notes
    -----
    - Handles missing keys gracefully (assigns probability 0 or 1)
    - If only '0' observed: returns [1.0, 0.0]
    - If only '1' observed: returns [0.0, 1.0]
    - If both observed: returns normalized probabilities
    
    Examples
    --------
    >>> counts = {'0': 6000, '1': 2000}
    >>> retrieve_probabilities(counts)
    [0.75, 0.25]
    
    >>> counts = {'0': 8192}  # Only one outcome
    >>> retrieve_probabilities(counts)
    [1.0, 0.0]
    """
    state_zero = '0'
    state_one = '1'
    
    try:
        p0 = counts[state_zero] / (counts[state_zero] + counts[state_one])
        p1 = 1 - p0
    except KeyError:
        if list(counts.keys())[0] == state_zero:
            p0, p1 = 1.0, 0.0
        else:
            p0, p1 = 0.0, 1.0
    
    return [p0, p1]


def execute_circuit(qc, n_shots: int = 8192, device: str = 'CPU', seed: int = None):
    """
    Execute quantum circuit on Aer simulator.
    
    General-purpose function for executing quantum circuits using the Qiskit
    Aer simulator with statevector method. Useful for custom quantum algorithms
    that need direct circuit execution without the full runtime service setup.
    
    Parameters
    ----------
    qc : QuantumCircuit
        Quantum circuit to execute
    n_shots : int, optional
        Number of measurement shots (default: 8192)
    device : str, optional
        Device type: 'CPU' or 'GPU' (default: 'CPU')
        Note: GPU requires qiskit-aer-gpu installation
    
    Returns
    -------
    dict
        Measurement counts dictionary with bitstring keys and count values
        Example: {'0': 4123, '1': 4069}
    
    Notes
    -----
    - Uses statevector simulation method for exact state evolution
    - Automatically transpiles circuit with optimization level 3
    - Parallel threshold set to 50 qubits for statevector parallelization
    - For hardware execution, use get_backend_session() instead
    
    Examples
    --------
    >>> from qiskit import QuantumCircuit
    >>> from qbiocode.utils import execute_circuit
    >>> qc = QuantumCircuit(2, 2)
    >>> qc.h(0)
    >>> qc.cx(0, 1)
    >>> qc.measure([0, 1], [0, 1])
    >>> counts = execute_circuit(qc, n_shots=1024)
    >>> print(counts)
    {'00': 512, '11': 512}
    """
    from qiskit.compiler import transpile
    from qiskit_aer import AerSimulator
    
    backend = AerSimulator(method='statevector', device=device, 
                          statevector_parallel_threshold=50)
    tqc = transpile(qc, backend, optimization_level=3)
    # seed_simulator, without which the shot sampling is drawn from OS entropy. This call
    # used to omit it, so `compute_qensemble`'s documented `seed` parameter reached the
    # training-set selection but never the measurement -- every metric it reported drifted
    # between runs at an identical seed, and nothing said why.
    result = backend.run([tqc], shots=n_shots, seed_simulator=seed).result()
    return result.get_counts(tqc)
