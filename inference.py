import os, numpy as np, pandas as pd
from ml_logging.logger import get_logger
from training import LinearRegressionScratch

logger = get_logger()


def load_preprocess_artifacts(model_dir: str = "models"):
    d = np.load(os.path.join(model_dir, "preprocess.npz"), allow_pickle=True)
    return d["feature_names"].tolist(), d["means"], d["stds"]


def prepare_test_matrix(
    test_df: pd.DataFrame, feature_names, means, stds
) -> np.ndarray:
    num_cols = test_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in test_df.columns if c not in num_cols]
    for c in num_cols:
        test_df[c] = test_df[c].fillna(test_df[c].median())
    for c in cat_cols:
        test_df[c] = (
            test_df[c]
            .astype("category")
            .cat.add_categories("missing")
            .fillna("missing")
        )
    te = pd.get_dummies(test_df, columns=cat_cols, dtype=float)
    X = np.zeros((len(test_df), len(feature_names)), dtype=float)
    col_to_idx = {name: i for i, name in enumerate(feature_names)}
    for col in te.columns:
        if col in col_to_idx:
            X[:, col_to_idx[col]] = te[col].values
    stds_safe = np.where(stds == 0.0, 1.0, stds)
    return (X - means) / stds_safe


def predict_and_save_submission(
    test_df: pd.DataFrame,
    model_dir: str = "models",
    submissions_dir: str = "submissions",
    id_col: str = "Id",
    filename: str = None,
) -> str:
    os.makedirs(submissions_dir, exist_ok=True)
    feature_names, means, stds = load_preprocess_artifacts(model_dir)
    X = prepare_test_matrix(test_df.copy(), feature_names, means, stds)
    model = LinearRegressionScratch.load(model_dir)
    preds = model.predict(X)
    sub = pd.DataFrame({id_col: test_df[id_col].values, "SalePrice": preds})
    if filename is None:
        filename = f"submission_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
    out = os.path.join(submissions_dir, filename)
    sub.to_csv(out, index=False)
    logger.info("Wrote submission to %s", out)
    return out
