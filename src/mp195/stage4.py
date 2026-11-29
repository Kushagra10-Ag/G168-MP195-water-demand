"""Stage 4: drift, per-tower error, retrain v2, promotion rule, holdout predictions.

Owner: Vaibhav. Run from the repo root.
    python src/mp195/stage4.py --db scratch.db   # practice (after train.py --db scratch.db)
    python src/mp195/stage4.py                   # the real run: ONCE
"""

import argparse
from pathlib import Path
import sys

import mlflow
import pandas as pd
from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mp195.cleaning import clean_later, clean_train  # noqa: E402
from mp195.config import load_params, sha256_of_file  # noqa: E402
from mp195.modeling import NUMERIC_FEATURES, build_pipeline, split_xy  # noqa: E402
from mp195.monitoring import mae_by_group, overall_mae, psi_table  # noqa: E402
from mp195.predictions import write_predictions  # noqa: E402
from mp195.registry import export_model  # noqa: E402

try:
    from mp195.promotion import should_promote, split_by_date  # noqa: E402
except ImportError:
    def split_by_date(df, first_fraction=0.7):
        """Sort by date, then cut: the first 70% to retrain on, the last 30% to check on."""
        ordered = df.sort_values(["date", "record_id"]).reset_index(drop=True)
        cut = int(len(ordered) * first_fraction)
        return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()

    def should_promote(mae_v1, mae_v2, min_improvement=0.08):
        """Client rule: promote v2 only if its MAE is at least 8% lower than v1's."""
        return (mae_v1 - mae_v2) / mae_v1 >= min_improvement

try:
    from mp195.registry import (  # noqa: E402
        load_version,
        register_version,
        set_champion,
    )
except ImportError:
    def load_version(model_name, version):
        """Load a specific registered model version from MLflow."""
        return mlflow.sklearn.load_model(f"models:/{model_name}/{version}")

    def register_version(run_id, model_name, artifact_path="model"):
        """Register a run's model artifact as a new version and return its version."""
        return mlflow.register_model(
            f"runs:/{run_id}/{artifact_path}", model_name
        ).version

    def set_champion(model_name, version, alias="champion"):
        """Point the champion alias at the chosen registered model version."""
        MlflowClient().set_registered_model_alias(model_name, alias, version)


def find_v1_spec(params, model_name):
    """Which setting from params.yaml produced version 1? (read from its MLflow run)"""
    client = MlflowClient()
    run_id = client.get_model_version(model_name, "1").run_id
    run_name = client.get_run(run_id).data.tags["mlflow.runName"]
    return next(spec for spec in params["models"] if spec["run_name"] == run_name)


def main(practice=False):
    params = load_params()
    cfg = params["mlflow"]
    name = cfg["registered_model_name"]
    mlflow.set_tracking_uri("sqlite:///scratch.db" if practice else cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment_name"])

    versions = MlflowClient().search_model_versions(f"name='{name}'")
    if len(versions) != 1:
        sys.exit(
            f"Expected exactly 1 registered version (v1), found {len(versions)}. "
            "Stage 4 must run once, right after train.py."
        )

    train_raw = pd.read_csv(params["data"]["train_path"])
    later_raw = pd.read_csv(params["data"]["later_path"])
    holdout = pd.read_csv(params["data"]["holdout_path"])
    train, _ = clean_train(train_raw, later_raw, holdout)
    later = clean_later(later_raw, holdout)

    # 1. drift: cleaned train vs later, every numeric column
    psi_values = psi_table(train, later, NUMERIC_FEATURES)
    most_drifted = max(psi_values, key=psi_values.get)

    # 2. v1's error on later.csv, separately for each tower
    v1 = load_version(name, 1)
    group_mae = mae_by_group(v1, later, params["columns"]["group_column"])
    worst_group = max(group_mae, key=group_mae.get)

    # 3. retrain v2 on train + first 70% of later, compare on the last 30%
    first_part, check_part = split_by_date(later, 0.7)
    mae_v1 = overall_mae(v1, check_part)
    spec = find_v1_spec(params, name)
    train_v2 = pd.concat([train, first_part], ignore_index=True)
    v2 = build_pipeline(spec["kind"], spec["params"])
    x_v2, y_v2 = split_xy(train_v2)
    v2.fit(x_v2, y_v2)
    mae_v2 = overall_mae(v2, check_part)

    with mlflow.start_run(run_name="v2_retrain") as run:
        mlflow.log_param("data_sha256", sha256_of_file(params["data"]["train_path"]))
        mlflow.log_param("model_kind", spec["kind"])
        mlflow.log_param("n_train_rows", len(train_v2))
        mlflow.log_params(spec["params"])
        mlflow.log_metric("mae_v1_check", mae_v1)
        mlflow.log_metric("mae_v2_check", mae_v2)
        mlflow.sklearn.log_model(
            v2, name=cfg["artifact_path"], serialization_format="cloudpickle"
        )
        v2_version = register_version(run.info.run_id, name, cfg["artifact_path"])

    # 4. the client's rule: promote only if v2 is at least 8% better
    promote = should_promote(mae_v1, mae_v2)
    champion_version = v2_version if promote else 1
    set_champion(name, champion_version, cfg["alias"])
    champion = v2 if promote else v1

    # 5. files for the service and for marking
    out_path = (
        "scratch_predictions.csv"
        if practice
        else "predictions/holdout_predictions.csv"
    )
    write_predictions(champion, holdout, out_path)
    if not practice:
        export_model(champion, params["training"]["export_path"])

    print("\n--- paste into reports/findings.yaml ---")
    print("monitoring:")
    print("  psi:")
    for col, value in psi_values.items():
        print(f"    {col}: {value:.4f}")
    print(f"  most_drifted_feature: {most_drifted}")
    print("  mae_by_group:")
    for group, value in group_mae.items():
        print(f"    '{group}': {value:.2f}")
    print(f"  worst_served_group: {worst_group}")
    print(f"  mae_v1_on_check: {mae_v1:.2f}")
    print(f"  mae_v2_on_check: {mae_v2:.2f}")
    print(f"  decision: {'promote' if promote else 'keep'}")
    print(f"\nIn the tracking: block set champion_version: {champion_version}")
    print(f"Improvement of v2 over v1: {(mae_v1 - mae_v2) / mae_v1:.1%} (rule needs 8%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db", help="practice mode: use scratch.db (made by train.py --db)"
    )
    args = parser.parse_args()
    main(practice=bool(args.db))
