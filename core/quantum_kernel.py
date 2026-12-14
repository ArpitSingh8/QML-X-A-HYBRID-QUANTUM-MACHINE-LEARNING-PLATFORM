import numpy as np
from sklearn.svm import SVC
from core.quantum_circuit import fidelity_kernel_value


class FidelityKernel:
    def evaluate(self, X1, X2=None):
        X1 = np.asarray(X1, dtype=float)
        X2 = X1 if X2 is None else np.asarray(X2, dtype=float)
        matrix = np.empty((len(X1), len(X2)), dtype=float)
        for i, x1 in enumerate(X1):
            for j, x2 in enumerate(X2):
                matrix[i, j] = fidelity_kernel_value(x1, x2)
        return matrix


def train_quantum_kernel_svm(X_train, y_train):
    kernel = FidelityKernel()
    train_matrix = kernel.evaluate(X_train)
    train_matrix = (train_matrix + train_matrix.T) / 2.0
    np.fill_diagonal(train_matrix, 1.0)
    model = SVC(kernel="precomputed", C=1.0)
    model.fit(train_matrix, y_train)
    return model, kernel, train_matrix
