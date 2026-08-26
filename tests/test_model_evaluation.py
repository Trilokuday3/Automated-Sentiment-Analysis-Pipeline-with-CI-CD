import json
import pickle

import numpy as np
import pytest

from src.model import model_evaluation as me


class DummyModel:
    """A trivial stand-in for a fitted classifier so evaluate_model can be
    tested without training a real LightGBM model."""

    def predict(self, X):
        return np.array([1 if row.sum() > 0 else 0 for row in X])


# --- evaluate_model ---

def test_evaluate_model_returns_report_and_confusion_matrix():
    X_test = np.array([[1, 1], [0, 0], [1, 0], [0, 1]])
    y_test = np.array([1, 0, 1, 0])

    report, cm, y_pred = me.evaluate_model(DummyModel(), X_test, y_test)

    assert "accuracy" in report
    assert cm.shape == (2, 2)
    assert len(y_pred) == len(y_test)


# --- check_quality_gate ---

def test_check_quality_gate_passes_when_accuracy_meets_minimum():
    me.check_quality_gate({"accuracy": 0.75}, min_accuracy=0.70)  # should not raise


def test_check_quality_gate_raises_when_accuracy_below_minimum():
    with pytest.raises(ValueError):
        me.check_quality_gate({"accuracy": 0.50}, min_accuracy=0.70)


def test_check_quality_gate_raises_when_accuracy_missing():
    with pytest.raises(ValueError):
        me.check_quality_gate({}, min_accuracy=0.70)


# --- save_metrics ---

def test_save_metrics_writes_expected_json(tmp_path):
    file_path = tmp_path / "reports" / "metrics.json"
    report = {
        "accuracy": 0.8,
        "macro avg": {"precision": 0.7, "recall": 0.6, "f1-score": 0.65},
        "weighted avg": {"precision": 0.75, "recall": 0.8, "f1-score": 0.77},
    }

    me.save_metrics(report, str(file_path))

    with open(file_path) as f:
        saved = json.load(f)
    assert saved == {
        "accuracy": 0.8,
        "macro_avg_precision": 0.7,
        "macro_avg_recall": 0.6,
        "macro_avg_f1-score": 0.65,
        "weighted_avg_precision": 0.75,
        "weighted_avg_recall": 0.8,
        "weighted_avg_f1-score": 0.77,
    }


# --- save_confusion_matrix_data ---

def test_save_confusion_matrix_data_writes_expected_csv(tmp_path):
    file_path = tmp_path / "reports" / "confusion_matrix_data.csv"
    y_test = np.array([1, 0, -1])
    y_pred = np.array([1, 0, 0])

    me.save_confusion_matrix_data(y_test, y_pred, str(file_path))

    content = file_path.read_text().strip().splitlines()
    assert content[0] == "actual,predicted"
    assert content[1:] == ["1,1", "0,0", "-1,0"]


# --- save_model_info ---

def test_save_model_info_writes_expected_json(tmp_path):
    file_path = tmp_path / "experiment_info.json"
    me.save_model_info("run123", "lgbm_model", str(file_path))

    with open(file_path) as f:
        saved = json.load(f)
    assert saved == {"run_id": "run123", "model_path": "lgbm_model"}


# --- load_params / load_data / load_model / load_vectorizer ---

def test_load_params_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        me.load_params("does_not_exist.yaml")


def test_load_data_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        me.load_data("does_not_exist.csv")


def test_load_model_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        me.load_model("does_not_exist.pkl")


def test_load_vectorizer_roundtrip(tmp_path):
    file_path = tmp_path / "vec.pkl"
    with open(file_path, "wb") as f:
        pickle.dump({"dummy": "vectorizer"}, f)

    assert me.load_vectorizer(str(file_path)) == {"dummy": "vectorizer"}
