import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import typer
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .sample_data import make_sample_feature_table

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

app = typer.Typer(help="Week 3 ML baseline CLI")


@app.callback()
def main() -> None:
    """Command group for baseline utilities."""
    return


@app.command("make-sample-data")
def make_sample_data(
    root: Path | None = None,
    n_users: int = 50,
    seed: int = 42,
) -> None:
    """Generate a sample features table under data/processed."""
    out_path = make_sample_feature_table(root=root, n_users=n_users, seed=seed)
    typer.echo(f"Saved to: {out_path}")


@app.command()
def train(
    target: str = typer.Option(..., "--target", help="Target column name (e.g., is_high_value)."),
    data_path: Path = typer.Option(
        Path("data/processed/features.csv"),
        "--data-path",
        help="Path to features table (.csv).",
    ),
    holdout_size: float = typer.Option(0.2, "--holdout-size", help="Holdout fraction."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
    runs_dir: Path = typer.Option(Path("models/runs"), "--runs-dir", help="Base directory for saved runs."),
) -> None:
    # 1) load
    if not data_path.exists():
        raise typer.BadParameter(f"Data file not found: {data_path}")

    df = pd.read_csv(data_path)
    if target not in df.columns:
        raise typer.BadParameter(f"Target '{target}' not in columns: {list(df.columns)}")

    df = df.dropna(subset=[target]).reset_index(drop=True)
    y = df[target]
    X = df.drop(columns=[target])

    # 2) columns
    num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    # 3) preprocess + model
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
            ]), num_cols),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(handle_unknown="ignore")),
            ]), cat_cols),
        ],
        remainder="drop",
    )

    clf = Pipeline([
        ("pre", pre),
        ("model", LogisticRegression(max_iter=2000)),
    ])

    # 4) split (fallback without stratify إذا فشل)
    stratify = y
    try:
        X_train, X_hold, y_train, y_hold = train_test_split(
            X, y, test_size=holdout_size, random_state=seed, stratify=stratify
        )
    except Exception:
        X_train, X_hold, y_train, y_hold = train_test_split(
            X, y, test_size=holdout_size, random_state=seed
        )

    # 5) train
    clf.fit(X_train, y_train)

    # 6) report
    y_pred = clf.predict(X_hold)
    report = classification_report(y_hold, y_pred, zero_division=0)
    typer.echo("\nClassification Report:\n")
    typer.echo(report)

    # 7) save run
    ts = datetime.utcnow().strftime("%Y-%m-%dT%H%M%SZ")
    run_dir = runs_dir / f"{ts}_classification_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)

    dump(clf, run_dir / "model.joblib")
    (run_dir / "report.txt").write_text(report, encoding="utf-8")
    (run_dir / "params.json").write_text(
        json.dumps(
            {
                "target": target,
                "data_path": str(data_path),
                "holdout_size": holdout_size,
                "seed": seed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    typer.echo(f"\nSaved run: {run_dir}")


if __name__ == "__main__":
    app()
