import numpy as np
from src.models.wrappers import ModelWrapper


def filter_and_predict(
    X_ctx: np.ndarray,
    y_ctx: np.ndarray,
    X_test: np.ndarray,
    suspicion_scores: np.ndarray,
    filter_frac: float = 0.20,
    model_name: str = "tabpfn",
):
    """Drop the top filter_frac most suspicious rows and predict on the remaining context."""
    n_keep = int(len(X_ctx) * (1.0 - filter_frac))
    keep_idx = np.argsort(suspicion_scores)[:n_keep]

    model = ModelWrapper(model_name=model_name).fit(X_ctx[keep_idx], y_ctx[keep_idx])
    probs = model.predict_proba(X_test)
    preds = np.argmax(probs, axis=1)
    return probs, preds, keep_idx


def subset_voting_predict(
    X_ctx: np.ndarray,
    y_ctx: np.ndarray,
    X_test: np.ndarray,
    n_subsets: int = 10,
    subsample_frac: float = 0.70,
    model_name: str = "tabpfn",
    seed: int = 42,
):
    """Average predicted probabilities across multiple random context subsets."""
    rng = np.random.default_rng(seed)
    n_sub = int(len(X_ctx) * subsample_frac)
    all_probs = []

    for _ in range(n_subsets):
        idx = rng.choice(len(X_ctx), size=n_sub, replace=False)
        m = ModelWrapper(model_name=model_name).fit(X_ctx[idx], y_ctx[idx])
        all_probs.append(m.predict_proba(X_test))

    avg_probs = np.mean(np.stack(all_probs, axis=0), axis=0)
    preds = np.argmax(avg_probs, axis=1)
    return avg_probs, preds