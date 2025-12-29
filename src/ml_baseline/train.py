from dataclasses import dataclass
from pathlib import Path
import hashlib
import subprocess
import sys

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans

def fit_kmeans(df: pd.DataFrame, *, k: int = 5):
    num = df.select_dtypes(include=["number"]).columns
    cat = df.select_dtypes(exclude=["number"]).columns

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
            ]), num),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(handle_unknown="ignore")),
            ]), cat),
        ]
    )

    model = Pipeline([
        ("pre", pre),
        ("kmeans", KMeans(n_clusters=k, n_init="auto", random_state=42)),
    ])

    model.fit(df)
    return model
@dataclass(frozen=True)
class TrainCfg:
    features_path: Path
    target: str

    id_cols: tuple[str, ...] = ("id",)
    time_col: str | None = None
    group_col: str | None = None

    pos_label: str | int = 1
    threshold_strategy: str = "fixed"
    threshold_value: float = 0.5
    min_precision: float = 0.8

    session_id: int = 42
    train_size: float = 0.8
    fold: int = 5

    sort_metric: str = "AUC"
    tune_metric: str = "AUC"
    tune_iters: int = 25
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _pip_freeze() -> str:
    try:
        return subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"],
            text=True
        )
    except Exception as e:
        return f"# pip freeze failed: {e!r}\n"
