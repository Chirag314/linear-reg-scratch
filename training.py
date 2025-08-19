import os, numpy as np
from ml_logging.logger import get_logger

logger = get_logger()


class LinearRegressionScratch:
    def __init__(self, lr: float = 0.01, epochs: int = 2000, l2: float = 0.0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.w = None
        self.b = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray):
        n, d = X.shape
        self.w = np.zeros(d, dtype=float)
        self.b = 0.0
        for t in range(self.epochs):
            y_pred = X @ self.w + self.b
            err = y_pred - y
            grad_w = (2.0 / n) * (X.T @ err) + (2.0 * self.l2 / n) * self.w
            grad_b = (2.0 / n) * np.sum(err)
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
            if (t + 1) % max(1, self.epochs // 10) == 0:
                mse = float(np.mean(err**2))
                logger.info(f"Epoch {t + 1}/{self.epochs} - MSE: {mse:.4f}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise ValueError("Model not fitted yet.")
        return X @ self.w + self.b

    def save(self, model_dir: str = "models"):
        os.makedirs(model_dir, exist_ok=True)
        np.savez(os.path.join(model_dir, "model_weights.npz"), w=self.w, b=self.b)

    @classmethod
    def load(cls, model_dir: str = "models"):
        d = np.load(os.path.join(model_dir, "model_weights.npz"))
        m = cls()
        m.w = d["w"]
        m.b = float(d["b"])
        return m


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def save_preprocess_artifacts(feature_names, means, stds, model_dir: str = "models"):
    os.makedirs(model_dir, exist_ok=True)
    np.savez(
        os.path.join(model_dir, "preprocess.npz"),
        feature_names=np.array(feature_names, dtype=object),
        means=np.array(means, dtype=float),
        stds=np.array(stds, dtype=float),
    )
