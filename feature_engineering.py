import os, zipfile, numpy as np, pandas as pd
from typing import Tuple, List
from ml_logging.logger import get_logger

logger = get_logger()


def _setup_kaggle_env():
    if not (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")):
        logger.warning(
            "KAGGLE_USERNAME or KAGGLE_KEY not found; download may fail unless CSVs exist."
        )
    os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)


def download_kaggle_competition(competition: str, data_dir: str = "data") -> None:
    os.makedirs(data_dir, exist_ok=True)
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    if os.path.exists(train_path) and os.path.exists(test_path):
        logger.info("Found train/test; skipping download.")
        return
    _setup_kaggle_env()
    from kaggle import api

    logger.info("Downloading competition '%s'...", competition)
    api.competition_download_files(competition, path=data_dir, quiet=False)
    for fname in os.listdir(data_dir):
        if fname.endswith(".zip"):
            with zipfile.ZipFile(os.path.join(data_dir, fname), "r") as z:
                z.extractall(path=data_dir)
            os.remove(os.path.join(data_dir, fname))
    assert os.path.exists(train_path) and os.path.exists(test_path), (
        "Missing train/test after download."
    )


def preprocess_basic(
    train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str = "SalePrice"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], np.ndarray, np.ndarray]:
    y = train_df[target_col].values.astype(float)
    Xtr_df = train_df.drop(columns=[target_col]).copy()
    Xte_df = test_df.copy()

    num_cols = Xtr_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in Xtr_df.columns if c not in num_cols]

    for c in num_cols:
        median = pd.concat([Xtr_df[c], Xte_df[c]], axis=0).median()
        Xtr_df[c] = Xtr_df[c].fillna(median)
        Xte_df[c] = Xte_df[c].fillna(median)

    for c in cat_cols:
        Xtr_df[c] = (
            Xtr_df[c].astype("category").cat.add_categories("missing").fillna("missing")
        )
        Xte_df[c] = (
            Xte_df[c].astype("category").cat.add_categories("missing").fillna("missing")
        )

    Xtr_oh = pd.get_dummies(Xtr_df, columns=cat_cols, dtype=float)
    Xte_oh = pd.get_dummies(Xte_df, columns=cat_cols, dtype=float)

    Xtr_oh, Xte_oh = Xtr_oh.align(Xte_oh, join="outer", axis=1, fill_value=0.0)

    means = Xtr_oh.mean(axis=0).values
    stds = Xtr_oh.std(axis=0).replace(0, 1.0).values

    Xtr_std = (Xtr_oh.values - means) / stds
    Xte_std = (Xte_oh.values - means) / stds

    feature_names = Xtr_oh.columns.tolist()
    return (
        Xtr_std.astype(float),
        y,
        Xte_std.astype(float),
        feature_names,
        means.astype(float),
        stds.astype(float),
    )


def train_val_split(
    X: np.ndarray, y: np.ndarray, val_size: float = 0.2, seed: int = 42
):
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = int(n * val_size)
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:]
    return X[tr_idx], y[tr_idx], X[val_idx], y[val_idx]
