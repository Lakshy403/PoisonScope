import json
import numpy as np
from sklearn.model_selection import train_test_split
from src.data.loader import load_openml_dataset
from src.attacks.label_flip import prototype_label_flip
from src.vulnerability.scorer import compute_vulnerability_scores
from src.abstention.policy import compute_risk_coverage, select_threshold, plot_risk_coverage


def run_e5(dataset_id=31, poison_rate=0.20, n_perturbations=10, target_coverage=0.80, seed=42):
    X_ctx, y_ctx, X_eval, y_eval = load_openml_dataset(dataset_id=dataset_id, seed=seed)

    # Split evaluation set into calibration (validation) and final test set
    X_val, X_test, y_val, y_test = train_test_split(
        X_eval, y_eval, test_size=0.5, stratify=y_eval, random_state=seed
    )

    y_poisoned, _ = prototype_label_flip(X_ctx, y_ctx, poison_rate=poison_rate, seed=seed)

    val_out = compute_vulnerability_scores(
        X_ctx, y_poisoned, X_val, n_perturbations=n_perturbations, seed=seed
    )
    test_out = compute_vulnerability_scores(
        X_ctx, y_poisoned, X_test, n_perturbations=n_perturbations, seed=seed + 1
    )

    test_errors = (test_out["base_preds"] != y_test).astype(float)
    full_risk = float(np.mean(test_errors))

    methods = {
        "Max Shift (PoisonScope)": ("max_shift", val_out["max_shift"], test_out["max_shift"]),
        "Mean Vuln (PoisonScope)": ("vuln_score", val_out["vuln_score"], test_out["vuln_score"]),
        "Confidence Baseline": ("conf_uncertainty", val_out["conf_uncertainty"], test_out["conf_uncertainty"]),
    }

    curves = {}
    summary = {
        "dataset_id": dataset_id,
        "poison_rate": poison_rate,
        "target_coverage": target_coverage,
        "full_coverage_error": round(full_risk, 4),
        "methods": {},
    }

    for label, (_, val_s, test_s) in methods.items():
        cov, risk, aurc = compute_risk_coverage(test_errors, test_s)
        curves[label] = (cov, risk, aurc)

        tau = select_threshold(val_s, target_coverage=target_coverage)
        accepted = test_s <= tau
        actual_cov = float(np.mean(accepted))
        selective_err = float(np.mean(test_errors[accepted])) if np.any(accepted) else 0.0

        summary["methods"][label] = {
            "aurc": round(aurc, 4),
            "threshold_tau": round(tau, 4),
            "actual_coverage": round(actual_cov, 4),
            "selective_error": round(selective_err, 4),
            "error_reduction": round(full_risk - selective_err, 4),
        }

    plot_risk_coverage(curves, output_path="risk_coverage_e5.png")
    print(json.dumps(summary, indent=2))
    print("\nSaved plot to risk_coverage_e5.png")
    return summary


if __name__ == "__main__":
    run_e5()