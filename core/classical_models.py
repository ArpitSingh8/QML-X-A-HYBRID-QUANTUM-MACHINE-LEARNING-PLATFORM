from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


def train_classical_models(X_train, y_train):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Classical RBF SVM": SVC(kernel="rbf", C=1.0, gamma="scale"),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models
