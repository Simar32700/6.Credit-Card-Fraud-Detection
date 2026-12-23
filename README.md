# Credit Card Fraud Detection — Random Forest

Detect fraudulent card transactions using a reproducible Python pipeline: **Kaggle download → cleaning → stratified split → Random Forest → evaluation**.

## Dataset

[Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), collected by ULB's Machine Learning Group and Worldline: **284,807 transactions**, including **492 frauds**, from European cardholders over two days in September 2013.

- Inputs: `V1`–`V28` (anonymized PCA features), `Time` (seconds since the first transaction), and `Amount` (transaction amount).
- Target: `Class`, where **0 = legitimate** and **1 = fraud**.
- Original CSV SHA-256 and download URL: [data/source.json](data/source.json). Downloaded directly from Kaggle; no synthetic records or replacement source.
- Large raw/cleaned CSVs are generated locally and excluded from Git; the trained model is included. Review Kaggle's data license and terms before redistributing the dataset. Credit belongs to the original dataset creators.

## Run

Python **3.11**; dependency versions match the measured run.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python download_data.py
python train.py
python predict.py --input sample_transactions.csv --output results/predictions.csv
python -m unittest -v
```

If Kaggle's public endpoint requires login, manually download `creditcard.csv` from the linked page into `data/raw/`, then run training. Training recreates the cleaned CSV, model, sample inputs, metrics, and charts. Prediction inputs require all 30 feature columns; the saved training medians fill blank feature cells. Only load trusted joblib files.

## Cleaning and model

Schema and binary labels are checked; column whitespace is stripped; missing targets and exact duplicate rows are removed before splitting. Infinite feature values and negative `Time`/`Amount` become missing. **Median imputation is fitted on training data only.** Existing anonymized PCA features are used as supplied; no additional scaling is needed for the forest.

An **80/20 stratified split**, seed **42**, preserves the rare fraud class. The model uses **150 trees**, maximum depth **20**, and `class_weight='balanced_subsample'`. These fixed parameters use no test-set tuning. All training rows are retained without over/undersampling. Predictions use threshold **0.5**. Each tree learns feature splits; their class probabilities are averaged.

## Results

Measured results are recorded in [results/metrics.json](results/metrics.json); cleaning counts are in [results/cleaning_report.json](results/cleaning_report.json).

Cleaning removed **1,081 duplicates**, leaving **283,726 rows** (473 frauds). No missing cells or missing targets were found. Training used **226,980 rows**; testing used **56,746 rows**, including **95 frauds**.

| Held-out metric | Result |
|---|---:|
| Fraud precision | **95.83%** |
| Fraud recall | **72.63%** |
| Fraud F1 | **82.63%** |
| Average precision (PR summary) | **0.8143** |
| ROC AUC | 0.9496 |
| Accuracy | 99.9489% |
| Always-legitimate baseline accuracy | 99.8326% |

**69 frauds detected, 26 missed, 3 false alarms, and 56,648 legitimate transactions correctly classified.** These are measured holdout results, not training scores.

![Test confusion matrix and precision-recall curve](results/evaluation.png)

## Files and limitations

- `download_data.py`, `train.py`, `predict.py`: download, training/evaluation, and CSV inference.
- `data/processed/creditcard_cleaned.csv`: local cleaned dataset; `models/random_forest.joblib`: local imputer + model.
- `results/`: cleaning audit, full metrics, held-out predictions, feature importances, and evaluation chart.
- `sample_transactions.csv`: five legitimate and five fraudulent held-out feature rows for a runnable example; this intentionally selected sample is not an evaluation set.
- `test_project.py`: checks duplicate handling, invalid values/labels, and train-only imputation.

Accuracy is dominated by legitimate transactions, so fraud recall and average precision matter more. This is one random holdout on old, anonymized data; no temporal or external validation was performed, and duplicate removal does not guarantee unrelated transactions across splits. Source PCA preprocessing predates this project. Scores do not establish production performance; probabilities are uncalibrated. Future work: temporal validation, calibration, and threshold selection on a separate validation set based on investigation costs.
