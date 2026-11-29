import pytest

from mp195.train import pick_best


def test_pick_best_chooses_lowest_cv_mae_not_later_mae():
    results = [
        {"name": "a", "mae_cv": 30.0, "mae_later": 1.0},
        {"name": "b", "mae_cv": 10.0, "mae_later": 100.0},
        {"name": "c", "mae_cv": 20.0, "mae_later": 2.0},
    ]
    assert pick_best(results) is results[1]


def test_pick_best_rejects_empty_results():
    with pytest.raises(ValueError, match="No experiment results"):
        pick_best([])


def test_real_run_refuses_to_register_a_second_version(monkeypatch):
    from unittest.mock import Mock
    from mp195 import train

    monkeypatch.setattr(train, "load_params", lambda: {"mlflow": {
        "tracking_uri": "sqlite:///unused.db", "experiment_name": "test",
        "registered_model_name": "test-model",
    }})
    monkeypatch.setattr(train.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setattr(train.mlflow, "set_experiment", Mock())
    client = Mock()
    client.search_model_versions.return_value = [Mock(version="1")]
    monkeypatch.setattr(train.mlflow, "MlflowClient", lambda: client)
    read_csv = Mock()
    monkeypatch.setattr(train.pd, "read_csv", read_csv)
    with pytest.raises(RuntimeError, match="already exists"):
        train.main()
    read_csv.assert_not_called()
