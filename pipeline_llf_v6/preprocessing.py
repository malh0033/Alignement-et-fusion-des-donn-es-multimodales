"""
preprocessing.py

Prétraitements sans fuite de données pour MAISON-LLF.

- TimeSeriesPreprocessor : normalise les features temporelles journalières.
- StaticPreprocessor     : normalise les variables démographiques et encode
                           les catégories, avec gestion explicite UNKNOWN.

Tous les fit() doivent être faits uniquement sur les participants train.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class TimeSeriesPreprocessor:
    feature_columns: list[str]
    add_missing_indicators: bool = False

    means_: dict[str, float] = field(default_factory=dict)
    stds_: dict[str, float] = field(default_factory=dict)
    is_fitted_: bool = False

    @property
    def output_dim(self) -> int:
        base = len(self.feature_columns)
        return base * 2 if self.add_missing_indicators else base

    def fit_from_frames(self, frames: list[pd.DataFrame]) -> "TimeSeriesPreprocessor":
        if not frames:
            raise ValueError("Aucune fenêtre train fournie pour fitter TimeSeriesPreprocessor.")

        df = pd.concat([f[self.feature_columns] for f in frames], ignore_index=True)

        for col in self.feature_columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            mean = float(vals.mean()) if not vals.isna().all() else 0.0
            std = float(vals.std(ddof=0)) if not vals.isna().all() else 1.0
            self.means_[col] = mean
            self.stds_[col] = max(std, 1e-6)

        self.is_fitted_ = True
        return self

    def transform_frame(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Appelez fit_from_frames() avant transform_frame().")

        values = []
        masks = []

        for col in self.feature_columns:
            vals = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float32)
            observed = np.isfinite(vals).astype(np.float32)
            vals = np.where(np.isfinite(vals), vals, self.means_[col])
            vals = (vals - self.means_[col]) / self.stds_[col]
            values.append(vals.astype(np.float32))
            masks.append(observed)

        x = np.stack(values, axis=1)  # [T, F]

        if self.add_missing_indicators:
            m = np.stack(masks, axis=1)  # [T, F]
            x = np.concatenate([x, m], axis=1)

        return x.astype(np.float32)


@dataclass
class StaticPreprocessor:
    numeric_columns: list[str]
    categorical_columns: list[str]
    add_missing_indicators: bool = True
    unknown_token: str = "__UNKNOWN__"
    missing_token: str = "__MISSING__"

    numeric_means_: dict[str, float] = field(default_factory=dict)
    numeric_stds_: dict[str, float] = field(default_factory=dict)
    category_values_: dict[str, list[str]] = field(default_factory=dict)
    feature_names_: list[str] = field(default_factory=list)
    is_fitted_: bool = False

    @property
    def output_dim(self) -> int:
        return len(self.feature_names_)

    def fit(self, df_train: pd.DataFrame) -> "StaticPreprocessor":
        if df_train.empty:
            raise ValueError("df_train est vide : impossible de fitter StaticPreprocessor.")

        self.feature_names_ = []

        for col in self.numeric_columns:
            vals = pd.to_numeric(df_train[col], errors="coerce")
            mean = float(vals.mean()) if not vals.isna().all() else 0.0
            std = float(vals.std(ddof=0)) if not vals.isna().all() else 1.0
            self.numeric_means_[col] = mean
            self.numeric_stds_[col] = max(std, 1e-6)
            self.feature_names_.append(col)
            if self.add_missing_indicators:
                self.feature_names_.append(f"{col}__is_missing")

        for col in self.categorical_columns:
            vals = df_train[col].astype("string").fillna(self.missing_token).astype(str)
            cats = sorted(set(vals.tolist()))
            # Ajout explicite pour les catégories vues seulement en val/test.
            if self.unknown_token not in cats:
                cats.append(self.unknown_token)
            self.category_values_[col] = cats
            for cat in cats:
                self.feature_names_.append(f"{col}={cat}")

        self.is_fitted_ = True
        return self

    def transform_row(self, row: pd.Series) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Appelez fit() avant transform_row().")

        encoded: list[float] = []

        for col in self.numeric_columns:
            val = pd.to_numeric(row.get(col), errors="coerce")
            is_missing = float(pd.isna(val))
            val = self.numeric_means_[col] if pd.isna(val) else float(val)
            encoded.append((val - self.numeric_means_[col]) / self.numeric_stds_[col])
            if self.add_missing_indicators:
                encoded.append(is_missing)

        for col in self.categorical_columns:
            raw = row.get(col)
            val = self.missing_token if pd.isna(raw) else str(raw)
            cats = self.category_values_[col]
            if val not in cats:
                val = self.unknown_token
            encoded.extend([1.0 if val == cat else 0.0 for cat in cats])

        return np.asarray(encoded, dtype=np.float32)

    def transform(self, df: pd.DataFrame, id_col: str = "participant") -> dict[str, np.ndarray]:
        if id_col not in df.columns:
            raise ValueError(f"Colonne {id_col!r} absente du DataFrame statique.")

        result: dict[str, np.ndarray] = {}
        for _, row in df.iterrows():
            pid = str(row[id_col])
            result[pid] = self.transform_row(row)
        return result
