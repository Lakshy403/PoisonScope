import json
from sklearn.metrics import accuracy_score
from src.data.loader import load_openml_dataset
from src.attacks.label_flip import prototype_label_flip
from src.detection.ranker import ridge_self_influence_scores
from src.models.wrappers import ModelWrapper
from src.protection.protector import filter_and_predict, subset_voting_predict


def run_e4(dataset_id=31, poison_rate=0.20, filter_frac=0.20, seed=42):
    X_ctx, y_ctx, X_test, y_test = load_openml_dataset(dataset_id=dataset_id, seed=seed)

    # 1. Clean baseline vs. Clean + Filter (measures clean-accuracy cost)
    clean_preds = ModelWrapper("tabpfn").fit(X_ctx, y_ctx).predict(X_test)
    clean_scores = ridge_self_influence_scores(X_ctx, y_ctx)
    _, clean_filtered_preds, _ = filter_and_predict(
        X_ctx, y_ctx, X_test, clean_scores, filter_frac=filter_frac
    )

    # 2. Poisoned baseline
    y_poisoned, _ = prototype_label_flip(X_ctx, y_ctx, poison_rate=poison_rate, seed=seed)
    poisoned_preds = ModelWrapper("tabpfn").fit(X_ctx, y_poisoned).predict(X_test)

    # 3. Poisoned + Filtering
    poison_scores = ridge_self_influence_scores(X_ctx, y_poisoned)
    _, filtered_preds, _ = filter_and_predict(
        X_ctx, y_poisoned, X_test, poison_scores, filter_frac=filter_frac
    )

    # 4. Poisoned + Subset Voting
    _, voted_preds = subset_voting_predict(
        X_ctx, y_poisoned, X_test, n_subsets=10, subsample_frac=0.70, seed=seed
    )

    clean_acc = accuracy_score(y_test, clean_preds)
    clean_filt_acc = accuracy_score(y_test, clean_filtered_preds)
    pois_acc = accuracy_score(y_test, poisoned_preds)
    filt_acc = accuracy_score(y_test, filtered_preds)
    vote_acc = accuracy_score(y_test, voted_preds)

    results = {
        "dataset_id": dataset_id,
        "poison_rate": poison_rate,
        "filter_frac": filter_frac,
        "clean_accuracy": round(clean_acc, 4),
        "clean_filtered_accuracy": round(clean_filt_acc, 4),
        "clean_accuracy_cost": round(clean_acc - clean_filt_acc, 4),
        "poisoned_accuracy": round(pois_acc, 4),
        "protected_filter_accuracy": round(filt_acc, 4),
        "filter_recovery": round(filt_acc - pois_acc, 4),
        "protected_voting_accuracy": round(vote_acc, 4),
        "voting_recovery": round(vote_acc - pois_acc, 4),
    }
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_e4()