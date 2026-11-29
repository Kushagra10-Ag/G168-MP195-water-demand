"""Train and register v1 (owner: Vaibhav).

From the repository root:
    python src/mp195/train.py                 # real run, once
    python src/mp195/train.py --db scratch.db # practice, no model export
"""

import argparse
from pathlib import Path
import sys

import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mp195.cleaning import clean_later, clean_train  # noqa: E402
from mp195.config import load_params, sha256_of_file  # noqa: E402
from mp195.modeling import build_pipeline, split_xy  # noqa: E402
from mp195.registry import export_model, register_champion  # noqa: E402


def pick_best(results):
    """Choose the lowest cross-validation MAE, never the later-data MAE."""
    if not results:
        raise ValueError("No experiment results to select from")
    return min(results, key=lambda result: result["mae_cv"])


def main(db_uri=None, export=True):
    params = load_params()
    cfg = params["mlflow"]
    mlflow.set_tracking_uri(db_uri or cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment_name"])
    # A second real run would consume the version reserved for Stage 4.
    if export and mlflow.MlflowClient().search_model_versions(
        f"name='{cfg['registered_model_name']}'"
    ):
        raise RuntimeError("A registered model already exists. Use --db scratch.db to practise.")

    train_raw = pd.read_csv(params["data"]["train_path"])
    later_raw = pd.read_csv(params["data"]["later_path"])
    holdout = pd.read_csv(params["data"]["holdout_path"])
    data_sha = sha256_of_file(params["data"]["train_path"])
    train, log = clean_train(train_raw, later_raw, holdout)
    later = clean_later(later_raw, holdout)
    print("Cleaning log:", log)
    x_train, y_train = split_xy(train)
    x_later, y_later = split_xy(later)
    folds = KFold(n_splits=params["training"]["cv_folds"], shuffle=True, random_state=42)
    results = []
    for spec in params["models"]:
        with mlflow.start_run(run_name=spec["run_name"]) as run:
            pipe = build_pipeline(spec["kind"], spec["params"])
            mlflow.log_param("data_sha256", data_sha)
            mlflow.log_param("model_kind", spec["kind"])
            mlflow.log_param("n_train_rows", len(train))
            mlflow.log_params(spec["params"])
            scores = cross_val_score(
                pipe, x_train, y_train, cv=folds, scoring="neg_mean_absolute_error"
            )
            mae_cv = float(-scores.mean())
            pipe.fit(x_train, y_train)
            mae_later = float(mean_absolute_error(y_later, pipe.predict(x_later)))
            mlflow.log_metric("mae_cv", mae_cv)
            mlflow.log_metric("mae_later", mae_later)
            mlflow.sklearn.log_model(
                pipe, name=cfg["artifact_path"], serialization_format="cloudpickle"
            )
            results.append({
                "run_id": run.info.run_id, "name": spec["run_name"],
                "mae_cv": mae_cv, "mae_later": mae_later, "model": pipe,
            })
            print(f"{spec['run_name']:<16} mae_cv={mae_cv:9.1f} mae_later={mae_later:9.1f}")
    best = pick_best(results)
    version = register_champion(
        best["run_id"], cfg["registered_model_name"], cfg["alias"], cfg["artifact_path"]
    )
    if export:
        export_model(best["model"], params["training"]["export_path"])
    print("\n--- copy into reports/findings.yaml (tracking:) ---")
    print("experiment_name:", cfg["experiment_name"])
    print("best_run_id:", best["run_id"])
    print("registered_model_name:", cfg["registered_model_name"])
    print("champion_version:", version)
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", help="SQLite file for a practice run, e.g. scratch.db")
    args = parser.parse_args()
    if args.db:
        configured_uri = load_params()["mlflow"]["tracking_uri"]
        practice_uri = f"sqlite:///{args.db}"
        if configured_uri.startswith("sqlite:///") and (
            Path(args.db).resolve() == Path(configured_uri[len("sqlite:///"):]).resolve()
        ):
            parser.error("Practice database must differ from the real tracking database")
        main(db_uri=practice_uri, export=False)
    else:
        main()
