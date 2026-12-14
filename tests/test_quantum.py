import numpy as np
from core.quantum_circuit import build_feature_map, fidelity_kernel_value


def test_feature_map_qubit_count():
    assert build_feature_map([0.1, 0.2, 0.3]).num_qubits == 3


def test_kernel_self_similarity_is_one():
    x = np.array([0.2, 1.1])
    assert abs(fidelity_kernel_value(x, x) - 1.0) < 1e-8


def test_kernel_is_symmetric():
    x, y = np.array([0.2, 1.1]), np.array([0.7, 2.0])
    assert abs(fidelity_kernel_value(x, y) - fidelity_kernel_value(y, x)) < 1e-8
