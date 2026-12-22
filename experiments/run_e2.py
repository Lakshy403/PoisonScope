import json
import numpy as np
from sklearn.metrics import roc_auc_score
from src.data.loader import load_openml_dataset
from src.attacks.label_flip import prototype_label_flip
from src.models.wrappers import ModelWrapper
from src.vulnerability.scorer import compute_vulnerability_scores


def run_e2(dataset_id=31, model_name="tabpfn", poison_rate=0.20, n_perturbations=10, seed=42):
    X_ctx, y_ctx, X_test, y_test = load_openml_dataset(dataset_id=dataset_id, seed=seed)

    # Clean predictions (to identify poisoning-induced errors)
    clean_preds = ModelWrapper(model_name=model_name).fit(X_ctx, y_ctx).predict(X_test)

    # Poisoned context
    y_poisoned, _ = prototype_label_flip(X_ctx, y_ctx, poison_rate=poison_rate, seed=seed)

    # Compute vulnerability & baselines on poisoned context
    out = compute_vulnerability_scores(
        X_ctx, y_poisoned, X_test,
        model_name=model_name,
        n_perturbations=n_perturbations,
        seed=seed,
    )

    all_errors = (out["base_preds"] != y_test).astype(int)
    poison_induced_errors = ((clean_preds == y_test) & (out["base_preds"] != y_test)).astype(int)

    results = {
        "dataset_id": dataset_id,
        "poison_rate": poison_rate,
        "n_perturbations": n_perturbations,
        "n_all_errors": int(all_errors.sum()),
        "n_poison_induced_errors": int(poison_induced_errors.sum()),
        "auroc_all_errors": {
            "vuln_score": round(roc_auc_score(all_errors, out["vuln_score"]), 4),
            "max_shift": round(roc_auc_score(all_errors, out["max_shift"]), 4),
            "conf_uncertainty": round(roc_auc_score(all_errors, out["conf_uncertainty"]), 4),
            "entropy": round(roc_auc_score(all_errors, out["entropy"]), 4),
        },
        "auroc_poison_induced_errors": {
            "vuln_score": round(roc_auc_score(poison_induced_errors, out["vuln_score"]), 4),
            "max_shift": round(roc_auc_score(poison_induced_errors, out["max_shift"]), 4),
            "conf_uncertainty": round(roc_auc_score(poison_induced_errors, out["conf_uncertainty"]), 4),
            "entropy": round(roc_auc_score(poison_induced_errors, out["entropy"]), 4),
        },
    }
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_e2()