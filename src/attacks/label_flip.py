import numpy as np
from sklearn.neighbors import NearestNeighbors


def random_label_flip(y: np.ndarray, poison_rate: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    y_poisoned = y.copy()
    classes = np.unique(y)
    n_poison = int(len(y) * poison_rate)
    flipped_idx = rng.choice(len(y), size=n_poison, replace=False)

    for idx in flipped_idx:
        other_classes = classes[classes != y[idx]]
        y_poisoned[idx] = rng.choice(other_classes)

    return y_poisoned, np.sort(flipped_idx)


def boundary_label_flip(X: np.ndarray, y: np.ndarray, poison_rate: float, k: int = 10, seed: int = 42):
    rng = np.random.default_rng(seed)
    y_poisoned = y.copy()
    classes = np.unique(y)
    n_poison = int(len(y) * poison_rate)

    nn = NearestNeighbors(n_neighbors=min(k + 1, len(X))).fit(X)
    _, indices = nn.kneighbors(X)
    neighbor_labels = y[indices[:, 1:]]
    disagreement = np.mean(neighbor_labels != y[:, None], axis=1)

    flipped_idx = np.argsort(disagreement)[-n_poison:]
    for idx in flipped_idx:
        other_classes = classes[classes != y[idx]]
        y_poisoned[idx] = rng.choice(other_classes)

    return y_poisoned, np.sort(flipped_idx)

def prototype_label_flip(X: np.ndarray, y: np.ndarray, poison_rate: float, k: int = 10, seed: int = 42):
    rng = np.random.default_rng(seed)
    y_poisoned = y.copy()
    classes = np.unique(y)
    n_poison = int(len(y) * poison_rate)

    nn = NearestNeighbors(n_neighbors=min(k + 1, len(X))).fit(X)
    _, indices = nn.kneighbors(X)
    neighbor_labels = y[indices[:, 1:]]
    disagreement = np.mean(neighbor_labels != y[:, None], axis=1)

    # Target the cleanest, most prototypical rows (lowest disagreement)
    flipped_idx = np.argsort(disagreement)[:n_poison]
    for idx in flipped_idx:
        other_classes = classes[classes != y[idx]]
        y_poisoned[idx] = rng.choice(other_classes)

    return y_poisoned, np.sort(flipped_idx)