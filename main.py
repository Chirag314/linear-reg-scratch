import os, argparse, pandas as pd
from ml_logging.logger import get_logger
from exception_handling import PipelineError
from feature_engineering import (
    download_kaggle_competition,
    preprocess_basic,
    train_val_split,
)
from training import LinearRegressionScratch, rmse, save_preprocess_artifacts
from inference import predict_and_save_submission

logger = get_logger()


def maybe_submit_to_kaggle(
    competition: str, submission_path: str, submit: bool, message: str
):
    if not submit:
        return
    try:
        from kaggle import api
    except Exception as e:
        raise PipelineError(f"Kaggle API not available: {e}")
    api.competition_submit(
        file_name=submission_path, message=message, competition=competition
    )


def run_pipeline(args):
    download_kaggle_competition(args.competition, data_dir=args.data_dir)
    train_df = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(args.data_dir, "test.csv"))
    if args.run in ("all", "train"):
        X, y, X_test, feature_names, means, stds = preprocess_basic(
            train_df, test_df, target_col=args.target
        )
        X_tr, y_tr, X_va, y_va = train_val_split(
            X, y, val_size=args.val_size, seed=args.seed
        )
        model = LinearRegressionScratch(lr=args.lr, epochs=args.epochs, l2=args.l2)
        model.fit(X_tr, y_tr)
        va_pred = model.predict(X_va)
        logger.info("Validation RMSE: %.4f", rmse(y_va, va_pred))
        model.save(model_dir=args.models_dir)
        save_preprocess_artifacts(feature_names, means, stds, model_dir=args.models_dir)
    if args.run in ("all", "predict"):
        test_df = pd.read_csv(os.path.join(args.data_dir, "test.csv"))
        sub_path = predict_and_save_submission(
            test_df, model_dir=args.models_dir, submissions_dir=args.submissions_dir
        )
        logger.info("Saved submission at %s", sub_path)
        if args.auto_submit:
            maybe_submit_to_kaggle(args.competition, sub_path, True, args.submit_msg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="From-scratch Linear Regression on Kaggle House Prices"
    )
    p.add_argument(
        "--competition", default="house-prices-advanced-regression-techniques"
    )
    p.add_argument("--data_dir", default="data")
    p.add_argument("--models_dir", default="models")
    p.add_argument("--submissions_dir", default="submissions")
    p.add_argument("--target", default="SalePrice")
    p.add_argument("--run", choices=["all", "train", "predict"], default="all")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--l2", type=float, default=0.0)
    p.add_argument("--val_size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--auto_submit", action="store_true")
    p.add_argument("--submit_msg", default="Auto submission from CI/local")
    run_pipeline(p.parse_args())
