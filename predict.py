"""Score CSV transactions using the saved preprocessing and forest."""
import argparse
import joblib
import numpy as np
import pandas as pd
from train import ROOT, FEATURES

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=str(ROOT / 'sample_transactions.csv'))
    parser.add_argument('--output', default=str(ROOT / 'results/predictions.csv'))
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing feature columns: {sorted(missing)}')
    X = frame[FEATURES].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    for col in ['Time', 'Amount']:
        X.loc[X[col] < 0, col] = np.nan
    model = joblib.load(ROOT / 'models/random_forest.joblib')
    frame['fraud_probability'] = model.predict_proba(X)[:, 1]
    frame['prediction'] = (frame.fraud_probability >= .5).astype(int)
    frame.to_csv(args.output, index=False)
    print(frame[['prediction', 'fraud_probability']].to_string(index=False))

if __name__ == '__main__':
    main()
