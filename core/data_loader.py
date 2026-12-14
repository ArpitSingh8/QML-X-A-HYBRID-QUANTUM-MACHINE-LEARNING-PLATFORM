import pandas as pd
from sklearn.datasets import load_iris, load_wine, make_moons


def load_builtin_dataset(name):
    if name == "Iris (binary)":
        bunch = load_iris(as_frame=True)
        df = bunch.frame.copy()
        df = df[df["target"].isin([0, 1])].reset_index(drop=True)
        df["target"] = df["target"].map({0: "setosa", 1: "versicolor"})
        return df, "target"

    if name == "Wine (binary)":
        bunch = load_wine(as_frame=True)
        df = bunch.frame.copy()
        df = df[df["target"].isin([0, 1])].reset_index(drop=True)
        df["target"] = df["target"].map({0: "class_0", 1: "class_1"})
        return df, "target"

    if name == "Two Moons":
        X, y = make_moons(n_samples=180, noise=0.18, random_state=42)
        return pd.DataFrame({"feature_1": X[:, 0], "feature_2": X[:, 1],
                             "target": y.astype(str)}), "target"

    raise ValueError(f"Unknown dataset: {name}")


def load_uploaded_csv(uploaded_file, target_col):
    if target_col is None:
        raise ValueError("Choose a target column.")
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file)
    if target_col not in df.columns:
        raise ValueError("Target column is not present in the CSV.")
    return df, target_col
