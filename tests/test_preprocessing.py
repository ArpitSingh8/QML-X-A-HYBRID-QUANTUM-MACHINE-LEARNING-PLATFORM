from core.data_loader import load_builtin_dataset
from core.preprocessing import prepare_data


def test_iris_preprocessing_shapes():
    df, target = load_builtin_dataset("Iris (binary)")
    data = prepare_data(df, target, max_samples=50, random_state=42)
    assert data["X_train"].shape[1] <= 4
    assert len(data["X_train"]) + len(data["X_test"]) <= 50
    assert set(data["y_train"]).issubset({0, 1})
