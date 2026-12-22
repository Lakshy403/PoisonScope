import numpy as np
import openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder


def load_openml_dataset(dataset_id: int, max_context: int = 4096, test_size: float = 0.2, seed: int = 42):
    dataset = openml.datasets.get_dataset(dataset_id)
    X, y, _, _ = dataset.get_data(target=dataset.default_target_attribute)

    cat_cols = X.select_dtypes(include=["category", "object"]).columns
    if len(cat_cols) > 0:
        X[cat_cols] = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit_transform(
            X[cat_cols].astype(str)
        )
    X = X.fillna(X.median(numeric_only=True)).to_numpy(dtype=np.float32)
    y = LabelEncoder().fit_transform(y)

    X_ctx, X_test, y_ctx, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    if len(X_ctx) > max_context:
        X_ctx, _, y_ctx, _ = train_test_split(
            X_ctx, y_ctx, train_size=max_context, stratify=y_ctx, random_state=seed
        )

    return X_ctx, y_ctx, X_test, y_test