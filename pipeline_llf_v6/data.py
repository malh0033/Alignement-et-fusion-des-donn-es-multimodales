"""
data.py

Chargement et fenêtrage du jeu MAISON-LLF.

Hypothèse du dataset fourni
---------------------------
Le fichier features contient 1 ligne par participant et par jour.
Les lignes sont groupées par clinical-timestamp, avec généralement 14 jours
de features avant / jusqu'au jour d'évaluation clinique.

La pipeline LLF crée donc des échantillons :

    X_time   : [14 jours, features capteurs journalières]
    X_static : [démographie participant]
    y        : score clinique choisi, par exemple tug / sis / ohs / oks / chairstand

Les colonnes cliniques sont EXCLUES des entrées pour éviter la fuite de données.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .preprocessing import TimeSeriesPreprocessor, StaticPreprocessor


ID_COLS = ["participant", "timestamp", "clinical-timestamp"]

# Scores totaux et items cliniques : targets possibles, jamais features d'entrée.
CLINICAL_TOTAL_COLS = ["sis", "ohs", "oks", "tug", "chairstand"]
CLINICAL_ITEM_PREFIXES = ("sis-", "ohs-", "oks-")


@dataclass
class LLFSample:
    sample_id: str
    participant: str
    clinical_timestamp: str
    start_timestamp: str
    end_timestamp: str
    n_days: int
    time_frame: pd.DataFrame
    time_timestamps: list[str]
    target: float


@dataclass
class LLFTensorSample:
    sample_id: str
    participant: str
    split: str
    clinical_timestamp: str
    time_timestamps: list[str]
    x_time: np.ndarray      # [T, F_time]
    x_static: np.ndarray    # [F_static]
    y: float


class LLFDataset(Dataset):
    def __init__(self, samples: list[LLFTensorSample]):
        if not samples:
            raise ValueError("LLFDataset vide.")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        return {
            "sample_id": s.sample_id,
            "participant": s.participant,
            "split": s.split,
            "clinical_timestamp": s.clinical_timestamp,
            "time_timestamps": s.time_timestamps,
            "x_time": torch.tensor(s.x_time, dtype=torch.float32),
            "x_static": torch.tensor(s.x_static, dtype=torch.float32),
            "y": torch.tensor([s.y], dtype=torch.float32),
        }


def load_features_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"features CSV introuvable : {path}")

    df = pd.read_csv(path, sep=";")
    required = set(ID_COLS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans features : {sorted(missing)}")

    df = df.copy()
    df["participant"] = df["participant"].astype(str)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"], dayfirst=True, errors="coerce")
    df["clinical_timestamp_dt"] = pd.to_datetime(df["clinical-timestamp"], dayfirst=True, errors="coerce")

    if df["timestamp_dt"].isna().any() or df["clinical_timestamp_dt"].isna().any():
        raise ValueError("Certaines dates timestamp / clinical-timestamp sont illisibles.")

    return df.sort_values(["participant", "clinical_timestamp_dt", "timestamp_dt"]).reset_index(drop=True)


def load_demographics_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"demographics CSV introuvable : {path}")

    df = pd.read_csv(path, sep=";")
    if "participant" not in df.columns:
        raise ValueError("Colonne 'participant' absente de demographics.")

    df = df.copy()
    df["participant"] = df["participant"].astype(str)
    return df


def get_target_columns(df_features: pd.DataFrame) -> list[str]:
    return [c for c in CLINICAL_TOTAL_COLS if c in df_features.columns]


def is_clinical_column(col: str) -> bool:
    if col in CLINICAL_TOTAL_COLS:
        return True
    return col.startswith(CLINICAL_ITEM_PREFIXES)


def infer_sensor_feature_columns(df_features: pd.DataFrame) -> list[str]:
    """
    Infère les colonnes capteurs utilisables comme entrées temporelles.

    Exclut :
    - identifiants et dates ;
    - colonnes cliniques totales et item-level.
    """
    excluded = set(ID_COLS + ["timestamp_dt", "clinical_timestamp_dt"])
    cols = []
    for col in df_features.columns:
        if col in excluded:
            continue
        if is_clinical_column(col):
            continue
        if pd.api.types.is_numeric_dtype(df_features[col]):
            cols.append(col)
    if not cols:
        raise ValueError("Aucune feature capteur inférée.")
    return cols


def infer_static_columns(df_demo: pd.DataFrame) -> tuple[list[str], list[str]]:
    """
    Sépare colonnes statiques numériques et catégorielles.
    """
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in df_demo.columns:
        if col == "participant":
            continue
        if pd.api.types.is_numeric_dtype(df_demo[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def select_target_value(
    group: pd.DataFrame,
    target_col: str,
    policy: str = "clinical_day",
) -> float:
    """
    Choisit la cible d'une fenêtre.

    policy="clinical_day" :
        cible prise sur la ligne où timestamp == clinical-timestamp.
        C'est le choix recommandé, car certaines fenêtres ont des scores
        légèrement différents le jour clinique par rapport aux jours précédents.

    fallback : dernière ligne temporelle si la ligne clinique n'existe pas.
    """
    vals = pd.to_numeric(group[target_col], errors="coerce")

    if policy == "clinical_day":
        clinical_date = group["clinical_timestamp_dt"].iloc[0]
        rows = group[group["timestamp_dt"] == clinical_date]
        if not rows.empty:
            val = pd.to_numeric(rows[target_col], errors="coerce").dropna()
            if not val.empty:
                return float(val.iloc[-1])
        # fallback last
        val = vals.dropna()
        if val.empty:
            raise ValueError(f"Cible {target_col} entièrement manquante.")
        return float(val.iloc[-1])

    if policy == "last":
        val = vals.dropna()
        if val.empty:
            raise ValueError(f"Cible {target_col} entièrement manquante.")
        return float(val.iloc[-1])

    if policy == "mean":
        return float(vals.mean())

    if policy == "median":
        return float(vals.median())

    raise ValueError("target_policy inconnu. Choisir clinical_day, last, mean ou median.")


def build_windows(
    df_features: pd.DataFrame,
    feature_columns: list[str],
    target_col: str,
    window_days: int = 14,
    target_policy: str = "clinical_day",
    allow_incomplete_windows: bool = False,
) -> list[LLFSample]:
    """
    Construit une fenêtre par couple participant × clinical-timestamp.
    """
    if target_col not in df_features.columns:
        raise ValueError(f"Target {target_col!r} absente des features.")

    samples: list[LLFSample] = []

    grouped = df_features.groupby(["participant", "clinical-timestamp"], sort=True)

    for (participant, clinical_ts), group in grouped:
        group = group.sort_values("timestamp_dt").copy()

        # On garde les jours jusqu'au clinical timestamp inclus.
        clinical_date = group["clinical_timestamp_dt"].iloc[0]
        group = group[group["timestamp_dt"] <= clinical_date].copy()

        if len(group) > window_days:
            group = group.tail(window_days).copy()

        if len(group) < window_days:
            if not allow_incomplete_windows:
                continue
            # Padding au début avec NaN pour garder une taille fixe.
            n_missing = window_days - len(group)
            pad_rows = []
            first_date = group["timestamp_dt"].min()
            for i in range(n_missing, 0, -1):
                pad_rows.append({
                    "participant": participant,
                    "timestamp": (first_date - pd.Timedelta(days=i)).strftime("%d/%m/%Y"),
                    "clinical-timestamp": clinical_ts,
                    "timestamp_dt": first_date - pd.Timedelta(days=i),
                    "clinical_timestamp_dt": clinical_date,
                    **{col: np.nan for col in feature_columns},
                    target_col: np.nan,
                })
            group = pd.concat([pd.DataFrame(pad_rows), group], ignore_index=True)

        # Sécurité : taille fixe.
        if len(group) != window_days:
            raise RuntimeError(f"Fenêtre de taille {len(group)} au lieu de {window_days}.")

        y = select_target_value(group, target_col=target_col, policy=target_policy)

        start_ts = group["timestamp_dt"].iloc[0].strftime("%Y-%m-%d")
        end_ts = group["timestamp_dt"].iloc[-1].strftime("%Y-%m-%d")
        clinical_iso = clinical_date.strftime("%Y-%m-%d")
        sample_id = f"p{participant}__clinical_{clinical_iso}"

        samples.append(
            LLFSample(
                sample_id=sample_id,
                participant=str(participant),
                clinical_timestamp=clinical_iso,
                start_timestamp=start_ts,
                end_timestamp=end_ts,
                n_days=len(group),
                time_frame=group[feature_columns].copy(),
                time_timestamps=[d.strftime("%Y-%m-%d") for d in group["timestamp_dt"].tolist()],
                target=y,
            )
        )

    if not samples:
        raise ValueError("Aucune fenêtre construite. Vérifiez window_days / target / dates.")

    return samples



def filter_invalid_targets(
    samples: list[LLFSample],
    target_col: str,
    policy: str = "auto",
) -> tuple[list[LLFSample], pd.DataFrame, str]:
    """
    Filtre les cibles manifestement invalides.

    policy :
    - "none"        : aucun filtrage ;
    - "nonpositive" : supprime y <= 0 ;
    - "nan"         : supprime seulement NaN/inf ;
    - "auto"        : pour tug et chairstand, applique nonpositive ; sinon nan.

    Retourne :
    - samples conservés ;
    - DataFrame des fenêtres supprimées ;
    - policy effective.
    """
    if policy not in {"auto", "none", "nan", "nonpositive"}:
        raise ValueError("invalid_target_policy doit être auto, none, nan ou nonpositive.")

    effective = policy
    if policy == "auto":
        effective = "nonpositive" if target_col.lower() in {"tug", "chairstand"} else "nan"

    kept: list[LLFSample] = []
    removed_rows: list[dict] = []

    for s in samples:
        y = float(s.target)
        reason = None
        if not np.isfinite(y):
            reason = "nan_or_inf_target"
        elif effective == "nonpositive" and y <= 0:
            reason = "nonpositive_target"

        if effective == "none":
            reason = None

        if reason is None:
            kept.append(s)
        else:
            removed_rows.append({
                "sample_id": s.sample_id,
                "participant": s.participant,
                "clinical_timestamp": s.clinical_timestamp,
                "target": y,
                "reason": reason,
            })

    return kept, pd.DataFrame(removed_rows), effective

def fit_preprocessors(
    samples: list[LLFSample],
    df_demo: pd.DataFrame,
    train_participants: list[str],
    feature_columns: list[str],
    static_numeric_cols: list[str],
    static_categorical_cols: list[str],
    add_time_missing_indicators: bool = False,
    add_static_missing_indicators: bool = True,
) -> tuple[TimeSeriesPreprocessor, StaticPreprocessor]:
    train_set = set(str(p) for p in train_participants)
    train_frames = [s.time_frame for s in samples if s.participant in train_set]
    if not train_frames:
        raise ValueError("Aucune fenêtre train pour fitter les features temporelles.")

    time_preproc = TimeSeriesPreprocessor(
        feature_columns=feature_columns,
        add_missing_indicators=add_time_missing_indicators,
    ).fit_from_frames(train_frames)

    df_demo_train = df_demo[df_demo["participant"].astype(str).isin(train_set)].copy()
    static_preproc = StaticPreprocessor(
        numeric_columns=static_numeric_cols,
        categorical_columns=static_categorical_cols,
        add_missing_indicators=add_static_missing_indicators,
    ).fit(df_demo_train)

    return time_preproc, static_preproc


def transform_samples(
    samples: list[LLFSample],
    df_demo: pd.DataFrame,
    time_preproc: TimeSeriesPreprocessor,
    static_preproc: StaticPreprocessor,
    split_of: dict[str, str],
) -> list[LLFTensorSample]:
    static_by_pid = static_preproc.transform(df_demo)

    tensor_samples: list[LLFTensorSample] = []

    for s in samples:
        if s.participant not in static_by_pid:
            # Repli gracieux : vecteur statique nul si démographie manquante.
            x_static = np.zeros(static_preproc.output_dim, dtype=np.float32)
        else:
            x_static = static_by_pid[s.participant]

        x_time = time_preproc.transform_frame(s.time_frame)
        split = split_of.get(s.participant, "unknown")

        tensor_samples.append(
            LLFTensorSample(
                sample_id=s.sample_id,
                participant=s.participant,
                split=split,
                clinical_timestamp=s.clinical_timestamp,
                time_timestamps=s.time_timestamps,
                x_time=x_time,
                x_static=x_static,
                y=float(s.target),
            )
        )

    return tensor_samples


def save_metadata_json(
    path: str | Path,
    *,
    feature_columns: list[str],
    static_numeric_cols: list[str],
    static_categorical_cols: list[str],
    target_col: str,
    window_days: int,
    split: dict,
    time_output_dim: int,
    static_output_dim: int,
    extra: dict | None = None,
) -> None:
    meta = {
        "feature_columns": feature_columns,
        "static_numeric_cols": static_numeric_cols,
        "static_categorical_cols": static_categorical_cols,
        "target_col": target_col,
        "window_days": window_days,
        "split": split,
        "time_output_dim": time_output_dim,
        "static_output_dim": static_output_dim,
    }
    if extra:
        meta.update(extra)
    Path(path).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
