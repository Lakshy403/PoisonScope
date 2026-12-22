import json
import numpy as np
from sklearn.metrics import roc_auc_score
from src.data.loader import load_openml_dataset
from src.attacks.label_flip import prototype_label_flip
from src.detection.ranker import (
    knn_disagreement_scores,
    ridge_self_influence_scores,
    oof_tabpfn_self_loss,
)


def precision_at_k(is_poisoned: np.ndarray, scores: np.ndarray, k: int) -> float:
    top_k_idx = np.argsort(scores)[-k:]
    return float(np.mean(is_poisoned[top_k_idx]))


def run_e3(dataset_id=31, poison_rate=0.20, seed=42):
    X_ctx, y_ctx, _, _ = load_openml_dataset(dataset_id=dataset_id, seed=seed)
    y_poisoned, flipped_idx = prototype_label_flip(X_ctx, y_ctx, poison_rate=poison_rate, seed=seed)

    is_poisoned = np.zeros(len(y_ctx), dtype=int)
    is_poisoned[flipped_idx] = 1
    k = int(len(flipped_idx))

    rankers = {
        "knn_disagreement": knn_disagreement_scores(X_ctx, y_poisoned, k=10),
        "ridge_self_influence": ridge_self_influence_scores(X_ctx, y_poisoned, alpha=10.0),
        "oof_tabpfn_self_loss": oof_tabpfn_self_loss(X_ctx, y_poisoned, n_splits=5, seed=seed),
    }

    results = {"dataset_id": dataset_id, "poison_rate": poison_rate, "n_poisoned": k, "rankers": {}}
    for name, scores in rankers.items():
        results["rankers"][name] = {
            "auroc": round(roc_auc_score(is_poisoned, scores), 4),
            f"precision_at_{k}": round(precision_at_k(is_poisoned, scores, k), 4),
        }

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_e3()