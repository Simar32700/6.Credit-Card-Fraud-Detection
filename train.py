"""Clean Kaggle transactions, fit a Random Forest, and evaluate an untouched holdout."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             ConfusionMatrixDisplay, PrecisionRecallDisplay)

ROOT = Path(__file__).resolve().parent
FEATURES = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']

def clean_data(frame):
    frame = frame.copy()
    frame.columns = frame.columns.str.strip()
    if set(frame.columns) != set(FEATURES + ['Class']) or frame.columns.duplicated().any():
        raise ValueError('CSV must contain Time, V1..V28, Amount, and Class exactly once')
    report = {'original_rows': len(frame), 'original_missing_cells': int(frame.isna().sum().sum())}
    frame = frame[FEATURES + ['Class']].apply(pd.to_numeric, errors='raise')
    if not frame.Class.dropna().isin([0, 1]).all():
        raise ValueError('Class must be 0 (legitimate) or 1 (fraud)')
    report['missing_target_rows_removed'] = int(frame.Class.isna().sum())
    frame = frame.dropna(subset=['Class'])
    report['duplicate_rows_removed'] = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().reset_index(drop=True)
    frame[FEATURES] = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
    for col in ['Time', 'Amount']:
        frame.loc[frame[col] < 0, col] = np.nan
    frame['Class'] = frame.Class.astype(int)
    report.update(cleaned_rows=len(frame), missing_feature_cells=int(frame[FEATURES].isna().sum().sum()),
                  class_counts={str(k): int(v) for k, v in frame.Class.value_counts().items()})
    return frame, report

def main():
    for directory in ['data/processed', 'models', 'results']:
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    frame, report = clean_data(pd.read_csv(ROOT / 'data/raw/creditcard.csv'))
    frame.to_csv(ROOT / 'data/processed/creditcard_cleaned.csv', index=False)
    (ROOT / 'results/cleaning_report.json').write_text(json.dumps(report, indent=2) + '\n')
    X_train, X_test, y_train, y_test = train_test_split(
        frame[FEATURES], frame.Class, test_size=.2, stratify=frame.Class, random_state=42)
    model = Pipeline([('imputer', SimpleImputer(strategy='median')),
                      ('forest', RandomForestClassifier(n_estimators=150, max_depth=20,
                       min_samples_leaf=1, class_weight='balanced_subsample', n_jobs=-1, random_state=42))])
    print(f'Training on {len(X_train):,} transactions; holdout {len(X_test):,}', flush=True)
    model.fit(X_train, y_train)
    probability = model.predict_proba(X_test)[:, 1]
    prediction = (probability >= .5).astype(int)
    cm = confusion_matrix(y_test, prediction, labels=[0, 1])
    metrics = {'train_rows': len(X_train), 'test_rows': len(X_test), 'threshold': .5,
               'accuracy': accuracy_score(y_test, prediction),
               'fraud_precision': precision_score(y_test, prediction, zero_division=0),
               'fraud_recall': recall_score(y_test, prediction), 'fraud_f1': f1_score(y_test, prediction),
               'roc_auc': roc_auc_score(y_test, probability),
               'average_precision': average_precision_score(y_test, probability),
               'majority_baseline_accuracy': float((y_test == 0).mean()),
               'confusion_matrix': cm.tolist(), 'random_state': 42,
               'model_parameters': model.named_steps['forest'].get_params()}
    (ROOT / 'results/metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    joblib.dump(model, ROOT / 'models/random_forest.joblib', compress=3)
    pd.DataFrame({'cleaned_row': X_test.index, 'actual': y_test.to_numpy(),
                  'prediction': prediction, 'fraud_probability': probability}).to_csv(
                      ROOT / 'results/test_predictions.csv', index=False)
    sample_indices = list(y_test[y_test == 0].head(5).index) + list(y_test[y_test == 1].head(5).index)
    X_test.loc[sample_indices].to_csv(ROOT / 'sample_transactions.csv', index=False)
    importance = pd.Series(model.named_steps['forest'].feature_importances_, index=FEATURES).sort_values(ascending=False)
    importance.rename('importance').to_csv(ROOT / 'results/feature_importance.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ConfusionMatrixDisplay(cm, display_labels=['Legitimate', 'Fraud']).plot(ax=axes[0], colorbar=False)
    axes[0].set_title('Held-out test confusion matrix')
    PrecisionRecallDisplay.from_predictions(y_test, probability, ax=axes[1], name='Random Forest')
    axes[1].set_title('Fraud precision-recall curve')
    fig.tight_layout()
    fig.savefig(ROOT / 'results/evaluation.png', dpi=160)
    plt.close(fig)
    print(json.dumps({k: v for k, v in metrics.items() if k != 'model_parameters'}, indent=2), flush=True)

if __name__ == '__main__':
    main()
