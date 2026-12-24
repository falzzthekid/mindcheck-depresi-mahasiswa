import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class StressFeatureEngineering(BaseEstimator, TransformerMixin):
    """Menambahkan fitur interaksi stres tanpa mempelajari statistik dari data."""

    required_columns = (
        "Academic Pressure",
        "Financial Stress",
        "Study Satisfaction",
    )

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("StressFeatureEngineering memerlukan input pandas DataFrame.")
        missing_columns = set(self.required_columns).difference(X.columns)
        if missing_columns:
            raise ValueError(
                f"Kolom untuk fitur interaksi tidak ditemukan: {sorted(missing_columns)}"
            )
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("StressFeatureEngineering memerlukan input pandas DataFrame.")
        missing_columns = set(self.required_columns).difference(X.columns)
        if missing_columns:
            raise ValueError(
                f"Kolom untuk fitur interaksi tidak ditemukan: {sorted(missing_columns)}"
            )
        transformed = X.copy()
        transformed["Total_Stress"] = (
            transformed["Academic Pressure"] + transformed["Financial Stress"]
        )
        transformed["Net_Pressure"] = (
            transformed["Academic Pressure"] - transformed["Study Satisfaction"]
        )
        return transformed

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_
        return np.asarray(
            [*input_features, "Total_Stress", "Net_Pressure"],
            dtype=object,
        )
