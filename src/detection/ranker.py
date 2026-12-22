import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.models.wrappers import ModelWrapper


def knn_disagreement_scores(X_ctx: np.ndarray, y_ctx: np.ndarray, k: int = 10) -> np.ndarray:
    """Higher score = row's label disagrees with its feature-space neighbors."""
    X_scaled = StandardScaler().fit_transform(X_ctx)
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(X_scaled))).fit(X_scaled)
    _, indices = nn.kneighbors(X_scaled)
    neighbor_labels = y_ctx[indices[:, 1:]]
    return np.mean(neighbor_labels != y_ctx[:, None], axis=1)


def ridge_self_influence_scores(X_ctx: np.ndarray, y_ctx: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    """
    TICDA-style closed-form ridge LOO self-influence on standardized features.
    Higher score = observed label is poorly supported by the rest of the context.
    """
    X_s = StandardScaler().fit_transform(X_ctx)
    X_aug = np.hstack([X_s, np.ones((len(X_s), 1), dtype=np.float32)])
    Y = OneHotEncoder(sparse_output=False).fit_transform(y_ctx.reshape(-1, 1))

    # Hat matrix H = X (X^T X + alpha I)^-1 X^T
    gram = X_aug.T @ X_aug + alpha * np.eye(X_aug.shape[1])
    inv_gram = np.linalg.inv(gram)
    W = inv_gram @ (X_aug.T @ Y)
    Y_hat = X_aug @ W

    # Diagonal of hat matrix (leverage h_ii)
    h_diag = np.sum((X_aug @ inv_gram) * X_aug, axis=1)
    residuals = Y - Y_hat
    loo_residuals = residuals / np.clip(1.0 - h_diag[:, None], 1e-6, None)

    return np.linalg.norm(loo_residuals, axis=1)


def oof_tabpfn_self_loss(
    X_ctx: np.ndarray,
    y_ctx: np.ndarray,
    model_name: str = "tabpfn",
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """
    Out-of-fold negative log-likelihood of each context row's label.
    Higher score = model strongly disagrees with the row's given label.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    losses = np.zeros(len(X_ctx), dtype=np.float64)
    eps = 1e-12

    for train_idx, val_idx in skf.split(X_ctx, y_ctx):
        m = ModelWrapper(model_name=model_name).fit(X_ctx[train_idx], y_ctx[train_idx])
        probs = m.predict_proba(X_ctx[val_idx])
        true_class_probs = probs[np.arange(len(val_idx)), y_ctx[val_idx]]
        losses[val_idx] = -np.log(np.clip(true_class_probs, eps, 1.0))

    return losses