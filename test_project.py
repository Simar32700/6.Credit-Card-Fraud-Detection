import unittest
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from train import clean_data, FEATURES

class CleaningTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame([{**dict.fromkeys(FEATURES, 1.), 'Class': 0},
                             {**dict.fromkeys(FEATURES, 2.), 'Class': 1}])

    def test_deduplication_and_invalid_features(self):
        df = self.fixture()
        df.loc[0, 'Amount'] = -1
        df.loc[0, 'V1'] = np.inf
        cleaned, audit = clean_data(pd.concat([df, df.iloc[[0]]]))
        self.assertEqual(audit['duplicate_rows_removed'], 1)
        self.assertEqual(audit['missing_feature_cells'], 2)
        self.assertEqual(len(cleaned), 2)

    def test_invalid_label_rejected(self):
        df = self.fixture()
        df.loc[0, 'Class'] = 2
        with self.assertRaises(ValueError):
            clean_data(df)

    def test_train_only_imputation(self):
        model = Pipeline([('imputer', SimpleImputer(strategy='median')),
                          ('forest', RandomForestClassifier(n_estimators=3, n_jobs=1, random_state=42))])
        model.fit(pd.DataFrame({'Amount': [1., 3., np.nan, 5.]}), [0, 0, 1, 1])
        before = model.named_steps['imputer'].statistics_.copy()
        probabilities = model.predict_proba(pd.DataFrame({'Amount': [np.nan, 1000.]}))
        np.testing.assert_array_equal(before, model.named_steps['imputer'].statistics_)
        self.assertEqual(before[0], 3.)
        self.assertEqual(probabilities.shape, (2, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.)

if __name__ == '__main__':
    unittest.main()
