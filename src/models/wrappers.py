from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier


class ModelWrapper:
    def __init__(self, model_name: str = "tabpfn", device: str = "auto"):
        self.model_name = model_name
        if model_name == "tabpfn":
            self.model = TabPFNClassifier(device=device)
        elif model_name == "xgboost":
            self.model = XGBClassifier(eval_metric="logloss", random_state=42)
        else:
            raise ValueError(f"Unsupported model: {model_name}")

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def predict(self, X):
        return self.model.predict(X)