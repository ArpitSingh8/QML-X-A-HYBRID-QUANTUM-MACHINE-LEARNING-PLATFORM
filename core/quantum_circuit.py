import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def build_feature_map(x):
    """Small ZZ-inspired feature map with one qubit per input feature."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 1 or n > 8:
        raise ValueError("This educational simulator supports 1–8 features/qubits.")
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
        qc.p(2.0 * float(x[q]), q)
    for q in range(n - 1):
        qc.cx(q, q + 1)
        qc.p(2.0 * (np.pi - float(x[q])) * (np.pi - float(x[q + 1])), q + 1)
        qc.cx(q, q + 1)
    return qc


def statevector_for_features(x):
    return Statevector.from_instruction(build_feature_map(x)).data


def fidelity_kernel_value(x1, x2):
    state1 = statevector_for_features(x1)
    state2 = statevector_for_features(x2)
    return float(abs(np.vdot(state1, state2)) ** 2)


def draw_feature_circuit(x):
    return build_feature_map(x).draw(output="text")
