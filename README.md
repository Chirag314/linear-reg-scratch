# ML From Scratch — Linear Regression on Kaggle House Prices

From-scratch NumPy linear regression (no sklearn/XGBoost). Works in VSCode, Kaggle, and CI.

## Local
```bash
pip install -r requirements.txt
# set env (PowerShell)
$env:KAGGLE_USERNAME="your_username"; $env:KAGGLE_KEY="your_key"
python main.py --run all
```

## CI
Add repository secrets `KAGGLE_USERNAME`, `KAGGLE_KEY`. Push to `main` to run.
