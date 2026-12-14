import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler


def prepare_data(df, target_col, test_size=0.25, max_samples=60, random_state=42):
    if target_col not in df.columns:
        raise ValueError("Target column not found.")
    working = df.copy().dropna(subset=[target_col])
    y_raw = working[target_col]
    X_df = working.drop(columns=[target_col]).select_dtypes(include=[np.number])
    if X_df.shape[1] == 0:
        raise ValueError("No numeric feature columns found.")
    if y_raw.nunique() < 2:
        raise ValueError("Classification requires at least two target classes.")

    classes = list(pd.Series(y_raw).unique())[:2]
    mask = y_raw.isin(classes)
    X_df, y_raw = X_df.loc[mask], y_raw.loc[mask]
    if len(X_df) > max_samples:
        X_df, _, y_raw, _ = train_test_split(
            X_df, y_raw, train_size=max_samples, stratify=y_raw, random_state=random_state
        )

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw.astype(str))
    if len(np.unique(y)) != 2:
        raise ValueError("Could not form two classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X_df.to_numpy(dtype=float), y, test_size=test_size,
        random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    n_components = min(4, X_train.shape[1], X_train.shape[0])
    if X_train.shape[1] > n_components:
        pca = PCA(n_components=n_components, random_state=random_state)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)
        feature_names = [f"PC{i+1}" for i in range(n_components)]
    else:
        feature_names = list(X_df.columns)

    angle_scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_train = angle_scaler.fit_transform(X_train)
    X_test = angle_scaler.transform(X_test)

    labels = [str(c) for c in encoder.classes_]
    return {
        "X_train": np.clip(X_train, 0, np.pi),
        "X_test": np.clip(X_test, 0, np.pi),
        "y_train": y_train, "y_test": y_test,
        "labels": labels, "feature_names": feature_names,
    }
