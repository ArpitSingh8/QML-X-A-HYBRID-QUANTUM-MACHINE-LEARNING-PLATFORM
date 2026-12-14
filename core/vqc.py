import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def _vqc_expectation(x, theta):
    x, theta = np.asarray(x, dtype=float), np.asarray(theta, dtype=float)
    n = len(x)
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.ry(float(x[q]), q)
    for q in range(n):
        qc.ry(float(theta[q]), q)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    state = Statevector.from_instruction(qc)
    probabilities = np.abs(state.data) ** 2
    # Qiskit uses qubit 0 as the least-significant statevector bit.
    return float(sum(p * (1.0 if (i & 1) == 0 else -1.0)
                     for i, p in enumerate(probabilities)))


class VQCModel:
    def __init__(self, theta):
        self.theta = np.asarray(theta, dtype=float)

    def predict_proba(self, X):
        scores = np.array([_vqc_expectation(x, self.theta) for x in X])
        p1 = np.clip((1.0 - scores) / 2.0, 1e-7, 1 - 1e-7)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def train_vqc(X_train, y_train, maxiter=35):
    X_train, y_train = np.asarray(X_train, dtype=float), np.asarray(y_train, dtype=int)
    n = X_train.shape[1]
    if n > 4:
        raise ValueError("VQC is limited to four features in this demo.")

    def loss(theta):
        probs = VQCModel(theta).predict_proba(X_train)[:, 1]
        return float(-np.mean(y_train * np.log(probs) + (1-y_train) * np.log(1-probs)))

    result = minimize(loss, np.zeros(n), method="COBYLA",
                      options={"maxiter": int(maxiter), "rhobeg": 0.5})
    return VQCModel(result.x)
