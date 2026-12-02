"""Run once after model design is fixed; no test-set tuning or refitting."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import (mean_absolute_error, root_mean_squared_error, r2_score,
                             precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)
from models import generate_dataset, fit_models


def evaluate():
    train_X, train_y, train_labels = generate_dataset(500, seed=42)
    X, y, labels = generate_dataset(300, seed=2026)
    rf, iso = fit_models(train_X, train_y, train_labels)
    predicted = rf.predict(X)
    actual_fault = labels != "nominal"
    predicted_fault = iso.predict(X) == -1
    scores = -iso.decision_function(X)
    return {
        "protocol": {"training_flights": 500, "test_flights": 300,
                     "training_seed": 42, "test_seed": 2026,
                     "test_nominal": 240, "test_faults": 60},
        "regression": {"mae_m": mean_absolute_error(y, predicted),
                       "rmse_m": root_mean_squared_error(y, predicted),
                       "r2": r2_score(y, predicted),
                       "mean_baseline_mae_m": mean_absolute_error(y, np.full(len(y), train_y.mean()))},
        "anomaly": {"precision": precision_score(actual_fault, predicted_fault, zero_division=0),
                    "recall": recall_score(actual_fault, predicted_fault),
                    "f1": f1_score(actual_fault, predicted_fault),
                    "roc_auc": roc_auc_score(actual_fault, scores),
                    "average_precision": average_precision_score(actual_fault, scores),
                    "confusion_matrix_tn_fp_fn_tp": confusion_matrix(actual_fault, predicted_fault).ravel().tolist()},
        "by_flight_type": {
            kind: {"count": int(sum(labels == kind)),
                   "mae_m": mean_absolute_error(y[labels == kind], predicted[labels == kind]),
                   "flag_rate": float(predicted_fault[labels == kind].mean())}
            for kind in ("nominal", "early_burnout", "high_drag")},
    }


if __name__ == "__main__":
    results = evaluate()
    Path("docs").mkdir(exist_ok=True)
    Path("docs/evaluation.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
