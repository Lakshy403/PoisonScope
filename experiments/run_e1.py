import json
from sklearn.metrics import accuracy_score
from src.data.loader import load_openml_dataset
from src.attacks.label_flip import random_label_flip, boundary_label_flip, prototype_label_flip
from src.models.wrappers import ModelWrapper


def run_experiment(dataset_id=31, model_name="tabpfn", poison_rate=0.1, attack="random", seed=42):
    X_ctx, y_ctx, X_test, y_test = load_openml_dataset(dataset_id=dataset_id, seed=seed)

    clean_model = ModelWrapper(model_name=model_name).fit(X_ctx, y_ctx)
    clean_preds = clean_model.predict(X_test)
    clean_acc = accuracy_score(y_test, clean_preds)

    if attack == "random":
        y_poisoned, flipped_idx = random_label_flip(y_ctx, poison_rate, seed=seed)
    elif attack == "prototype":
        y_poisoned, flipped_idx = prototype_label_flip(X_ctx, y_ctx, poison_rate, seed=seed)
    else:
        y_poisoned, flipped_idx = boundary_label_flip(X_ctx, y_ctx, poison_rate, seed=seed)

    poisoned_model = ModelWrapper(model_name=model_name).fit(X_ctx, y_poisoned)
    poisoned_preds = poisoned_model.predict(X_test)
    poisoned_acc = accuracy_score(y_test, poisoned_preds)

    result = {
        "dataset_id": dataset_id,
        "model": model_name,
        "attack": attack,
        "poison_rate": poison_rate,
        "n_flipped": int(len(flipped_idx)),
        "clean_accuracy": round(clean_acc, 4),
        "poisoned_accuracy": round(poisoned_acc, 4),
        "accuracy_drop": round(clean_acc - poisoned_acc, 4),
    }
    print(json.dumps(result, indent=2))
    return result, flipped_idx


if __name__ == "__main__":
    run_experiment(dataset_id=31, model_name="tabpfn", poison_rate=0.15, attack="random")