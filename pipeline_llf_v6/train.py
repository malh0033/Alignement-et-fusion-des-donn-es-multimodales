"""
train.py -- MAISON-LLF V6

Principe V6
-----------
Objectif principal du stage : produire des représentations fusionnées alignées.
Pour chaque patient/fenêtre et pour chaque timestamp de la fenêtre :

    H_fusion[t] = vecteur fusionné représentant les informations disponibles à t

La prédiction clinique est uniquement une tâche auxiliaire pour évaluer si ces
vecteurs contiennent une information utile.

Comparaison expérimentale principale :
    1) baseline_train_mean
       Prédit toujours la moyenne de y_train.

    2) fusion_architecture
       Architecture inspirée du schéma de stage :
       capteurs -> enrichissement contexte statique -> LSTM/GRU -> attention
       temporelle multi-head -> H_fusion[t] -> prédiction auxiliaire.
       C'est le seul modèle qui exporte les vecteurs fusionnés par timestamp.

    3) normal_prediction
       Prédiction directe classique sans sortie H_fusion. Ce modèle sert de
       comparaison : on vérifie si la représentation fusionnée donne une
       prédiction au moins aussi bonne qu'un modèle direct.

Exports importants
------------------
Par split :
    metrics_summary.csv
    predictions_all_models.csv
    fused_vectors_window_level.csv
    patient_timestamp_fused_vectors.csv

Multi-seeds :
    multi_seed_metrics.csv
    multi_seed_metrics_agg.csv
    multi_seed_predictions_all_models.csv
    multi_seed_fused_vectors_window_level.csv
    multi_seed_patient_timestamp_fused_vectors.csv
    patient_timestamp_fused_vectors_MAIN.csv

Le fichier le plus proche de l'objectif de stage est :
    patient_timestamp_fused_vectors.csv
avec les colonnes :
    patient, timestamp, z_000, z_001, ..., z_063
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .patient_split import split_patient_ids
from .data import (
    LLFDataset,
    load_features_csv,
    load_demographics_csv,
    get_target_columns,
    infer_sensor_feature_columns,
    infer_static_columns,
    build_windows,
    filter_invalid_targets,
    fit_preprocessors,
    transform_samples,
    save_metadata_json,
)
from .models import (
    FusionModelConfig,
    NormalModelConfig,
    FusionArchitectureModel,
    NormalPredictionModel,
)


MODEL_CHOICES = ["fusion_architecture", "normal_prediction"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


class TargetScaler:
    """Standardisation de y avec les statistiques du train uniquement."""

    def __init__(self) -> None:
        self.mean_: float = 0.0
        self.std_: float = 1.0
        self.is_fitted_: bool = False

    def fit(self, values: list[float]) -> "TargetScaler":
        arr = np.asarray(values, dtype=float)
        if arr.size == 0:
            raise ValueError("Impossible de fitter TargetScaler sur une liste vide.")
        self.mean_ = float(np.mean(arr))
        self.std_ = max(float(np.std(arr, ddof=0)), 1e-6)
        self.is_fitted_ = True
        return self

    def transform_value(self, value: float) -> float:
        if not self.is_fitted_:
            raise RuntimeError("Appelez fit() avant transform_value().")
        return float((value - self.mean_) / self.std_)

    def inverse_array(self, values: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Appelez fit() avant inverse_array().")
        return values * self.std_ + self.mean_


def collate_batch(batch: list[dict]) -> dict:
    return {
        "sample_id": [b["sample_id"] for b in batch],
        "participant": [b["participant"] for b in batch],
        "split": [b["split"] for b in batch],
        "clinical_timestamp": [b["clinical_timestamp"] for b in batch],
        "time_timestamps": [b["time_timestamps"] for b in batch],
        "x_time": torch.stack([b["x_time"] for b in batch], dim=0),
        "x_static": torch.stack([b["x_static"] for b in batch], dim=0),
        "y": torch.stack([b["y"] for b in batch], dim=0),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    if y_true.size == 0:
        return {
            "mse": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "r2": float("nan"),
            "pearson": float("nan"),
        }

    mse = float(np.mean((y_pred - y_true) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_pred - y_true)))

    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float("nan") if denom <= 1e-12 else 1.0 - float(np.sum((y_pred - y_true) ** 2)) / denom

    if len(y_true) < 2 or np.std(y_true) <= 1e-12 or np.std(y_pred) <= 1e-12:
        pearson = float("nan")
    else:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])

    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2, "pearson": pearson}


def baseline_train_mean_summary(
    split_seed: int,
    train_y: list[float],
    val_y: list[float],
    test_y: list[float],
) -> dict:
    baseline_value = float(np.mean(np.asarray(train_y, dtype=float)))

    train_pred = np.full(len(train_y), baseline_value, dtype=float)
    val_pred = np.full(len(val_y), baseline_value, dtype=float)
    test_pred = np.full(len(test_y), baseline_value, dtype=float)

    train_metrics = regression_metrics(np.asarray(train_y), train_pred)
    val_metrics = regression_metrics(np.asarray(val_y), val_pred) if val_y else {}
    test_metrics = regression_metrics(np.asarray(test_y), test_pred) if test_y else {}

    return {
        "split_seed": split_seed,
        "model": "baseline_train_mean",
        "best_epoch": 0,
        "train_rmse": train_metrics.get("rmse", float("nan")),
        "train_mae": train_metrics.get("mae", float("nan")),
        "train_r2": train_metrics.get("r2", float("nan")),
        "train_pearson": train_metrics.get("pearson", float("nan")),
        "val_rmse": val_metrics.get("rmse", float("nan")),
        "val_mae": val_metrics.get("mae", float("nan")),
        "val_r2": val_metrics.get("r2", float("nan")),
        "val_pearson": val_metrics.get("pearson", float("nan")),
        "test_rmse": test_metrics.get("rmse", float("nan")),
        "test_mae": test_metrics.get("mae", float("nan")),
        "test_r2": test_metrics.get("r2", float("nan")),
        "test_pearson": test_metrics.get("pearson", float("nan")),
        "baseline_value": baseline_value,
        "exports_h_fusion": False,
    }


def make_patient_timestamp_fused_vectors(fused_window_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convertit l'export window-level en export clair :
        patient, timestamp, z_000, ..., z_063

    Comme un même jour réel peut apparaître dans plusieurs fenêtres, les vecteurs
    sont moyennés par couple patient/timestamp.
    """
    if fused_window_df.empty:
        return pd.DataFrame()

    z_cols = sorted([c for c in fused_window_df.columns if c.startswith("z_")])
    if not z_cols:
        return pd.DataFrame()

    required = {"participant", "timestamp"}
    missing = required - set(fused_window_df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes pour patient/timestamp : {missing}")

    df = fused_window_df[["participant", "timestamp"] + z_cols].copy()
    df = df.dropna(subset=["participant", "timestamp"])
    df["participant"] = df["participant"].astype(str)
    df["timestamp"] = df["timestamp"].astype(str)

    for col in z_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    out = (
        df.groupby(["participant", "timestamp"], as_index=False)[z_cols]
        .mean()
        .sort_values(["participant", "timestamp"])
        .reset_index(drop=True)
    )
    out = out.rename(columns={"participant": "patient"})
    return out[["patient", "timestamp"] + z_cols]


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
) -> float:
    model.train()
    losses: list[float] = []

    for batch in loader:
        x_time = batch["x_time"].to(device)
        x_static = batch["x_static"].to(device)
        y = batch["y"].to(device)

        optimizer.zero_grad()
        out = model(x_time=x_time, x_static=x_static)
        loss = criterion(out["prediction"], y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def evaluate(
    model_name: str,
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    target_scaler: TargetScaler,
    export_fused_vectors: bool,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    model.eval()
    losses: list[float] = []
    pred_rows: list[dict] = []
    fused_rows: list[dict] = []

    for batch in loader:
        x_time = batch["x_time"].to(device)
        x_static = batch["x_static"].to(device)
        y = batch["y"].to(device)

        out = model(x_time=x_time, x_static=x_static)
        pred = out["prediction"]
        loss = criterion(pred, y)
        losses.append(float(loss.detach().cpu()))

        y_scaled = y.detach().cpu().numpy().reshape(-1)
        pred_scaled = pred.detach().cpu().numpy().reshape(-1)
        y_real = target_scaler.inverse_array(y_scaled)
        pred_real = target_scaler.inverse_array(pred_scaled)

        pred_attention = out.get("prediction_attention")
        if pred_attention is not None:
            pred_attention_np = pred_attention.detach().cpu().numpy()
        else:
            pred_attention_np = None

        for i in range(len(y_real)):
            pred_rows.append({
                "model": model_name,
                "sample_id": batch["sample_id"][i],
                "participant": batch["participant"][i],
                "split": batch["split"][i],
                "clinical_timestamp": batch["clinical_timestamp"][i],
                "target": float(y_real[i]),
                "prediction": float(pred_real[i]),
                "target_scaled": float(y_scaled[i]),
                "prediction_scaled": float(pred_scaled[i]),
                "absolute_error": float(abs(pred_real[i] - y_real[i])),
                "prediction_attention_weights": json.dumps(pred_attention_np[i].tolist()) if pred_attention_np is not None else None,
            })

        if export_fused_vectors and "h_fused" in out:
            h_fused = out["h_fused"].detach().cpu().numpy()  # [B, T, D]
            B, T, D = h_fused.shape
            for i in range(B):
                timestamps_i = batch["time_timestamps"][i]
                for t in range(T):
                    row = {
                        "model": model_name,
                        "sample_id": batch["sample_id"][i],
                        "participant": batch["participant"][i],
                        "split": batch["split"][i],
                        "clinical_timestamp": batch["clinical_timestamp"][i],
                        "timestamp": timestamps_i[t] if t < len(timestamps_i) else None,
                        "time_index": t,
                        "prediction_attention_weight": float(pred_attention_np[i, t]) if pred_attention_np is not None else float("nan"),
                    }
                    for j in range(D):
                        row[f"z_{j:03d}"] = float(h_fused[i, t, j])
                    fused_rows.append(row)

    df_pred = pd.DataFrame(pred_rows)
    df_fused = pd.DataFrame(fused_rows)

    metrics = {"loss": float(np.mean(losses)) if losses else float("nan")}
    if not df_pred.empty:
        metrics.update(regression_metrics(df_pred["target"].to_numpy(), df_pred["prediction"].to_numpy()))

    return metrics, df_pred, df_fused


def build_model(
    model_name: str,
    time_input_dim: int,
    static_input_dim: int,
    args: argparse.Namespace,
) -> nn.Module:
    if model_name == "fusion_architecture":
        cfg = FusionModelConfig(
            time_input_dim=time_input_dim,
            static_input_dim=static_input_dim,
            hidden_dim=args.hidden_dim,
            static_hidden_dim=args.static_hidden_dim,
            fusion_dim=args.fusion_dim,
            temporal_encoder=args.temporal_encoder,
            pooling=args.pooling,
            attention_heads=args.attention_heads,
            dropout=args.dropout,
        )
        return FusionArchitectureModel(cfg)

    if model_name == "normal_prediction":
        cfg = NormalModelConfig(
            time_input_dim=time_input_dim,
            static_input_dim=static_input_dim,
            hidden_dim=args.hidden_dim,
            static_hidden_dim=args.static_hidden_dim,
            temporal_encoder=args.normal_temporal_encoder,
            pooling=args.normal_pooling,
            dropout=args.dropout,
            use_static=not args.normal_sensor_only,
        )
        return NormalPredictionModel(cfg)

    raise ValueError(f"Modèle inconnu : {model_name}")


def train_model(
    model_name: str,
    split_seed: int,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    test_loader: DataLoader | None,
    time_input_dim: int,
    static_input_dim: int,
    args: argparse.Namespace,
    device: str,
    output_dir: Path,
    target_scaler: TargetScaler,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    model = build_model(model_name, time_input_dim, static_input_dim, args).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.MSELoss()

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0
    history_rows: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)

        train_metrics, _, _ = evaluate(
            model_name,
            model,
            train_loader,
            criterion,
            device,
            target_scaler,
            export_fused_vectors=False,
        )

        if val_loader is not None:
            val_metrics, _, _ = evaluate(
                model_name,
                model,
                val_loader,
                criterion,
                device,
                target_scaler,
                export_fused_vectors=False,
            )
            monitor_rmse = val_metrics["rmse"]
        else:
            val_metrics = {}
            monitor_rmse = train_metrics["rmse"]

        history_rows.append({
            "split_seed": split_seed,
            "model": model_name,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_rmse": train_metrics.get("rmse", float("nan")),
            "train_mae": train_metrics.get("mae", float("nan")),
            "train_r2": train_metrics.get("r2", float("nan")),
            "val_rmse": val_metrics.get("rmse", float("nan")),
            "val_mae": val_metrics.get("mae", float("nan")),
            "val_r2": val_metrics.get("r2", float("nan")),
        })

        if monitor_rmse < best_val_rmse:
            best_val_rmse = monitor_rmse
            best_epoch = epoch
            best_state = {
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "epoch": epoch,
                "monitor_rmse": monitor_rmse,
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(
                f"[{model_name}] epoch {epoch:04d} | "
                f"train_rmse={train_metrics.get('rmse', float('nan')):.4f} | "
                f"val_rmse={val_metrics.get('rmse', float('nan')):.4f} | "
                f"best_epoch={best_epoch}"
            )

        if args.early_stopping_patience > 0 and patience_counter >= args.early_stopping_patience:
            print(f"[{model_name}] early stopping epoch {epoch}, meilleur epoch={best_epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state["model_state_dict"])

    export_fused = model_name == "fusion_architecture" and not args.no_export_fused_vectors

    train_metrics, train_pred, train_fused = evaluate(
        model_name,
        model,
        train_loader,
        criterion,
        device,
        target_scaler,
        export_fused_vectors=export_fused,
    )

    if val_loader is not None:
        val_metrics, val_pred, val_fused = evaluate(
            model_name,
            model,
            val_loader,
            criterion,
            device,
            target_scaler,
            export_fused_vectors=export_fused,
        )
    else:
        val_metrics, val_pred, val_fused = {}, pd.DataFrame(), pd.DataFrame()

    if test_loader is not None:
        test_metrics, test_pred, test_fused = evaluate(
            model_name,
            model,
            test_loader,
            criterion,
            device,
            target_scaler,
            export_fused_vectors=export_fused,
        )
    else:
        test_metrics, test_pred, test_fused = {}, pd.DataFrame(), pd.DataFrame()

    for df in [train_pred, val_pred, test_pred, train_fused, val_fused, test_fused]:
        if not df.empty:
            df.insert(0, "split_seed", split_seed)

    pred_parts = [d for d in [train_pred, val_pred, test_pred] if not d.empty]
    fused_parts = [d for d in [train_fused, val_fused, test_fused] if not d.empty]

    pred_df = pd.concat(pred_parts, ignore_index=True) if pred_parts else pd.DataFrame()
    fused_df = pd.concat(fused_parts, ignore_index=True) if fused_parts else pd.DataFrame()

    summary = {
        "split_seed": split_seed,
        "model": model_name,
        "best_epoch": best_epoch,
        "train_rmse": train_metrics.get("rmse", float("nan")),
        "train_mae": train_metrics.get("mae", float("nan")),
        "train_r2": train_metrics.get("r2", float("nan")),
        "train_pearson": train_metrics.get("pearson", float("nan")),
        "val_rmse": val_metrics.get("rmse", float("nan")),
        "val_mae": val_metrics.get("mae", float("nan")),
        "val_r2": val_metrics.get("r2", float("nan")),
        "val_pearson": val_metrics.get("pearson", float("nan")),
        "test_rmse": test_metrics.get("rmse", float("nan")),
        "test_mae": test_metrics.get("mae", float("nan")),
        "test_r2": test_metrics.get("r2", float("nan")),
        "test_pearson": test_metrics.get("pearson", float("nan")),
        "baseline_value": float("nan"),
        "exports_h_fusion": model_name == "fusion_architecture",
        "fusion_dim": args.fusion_dim if model_name == "fusion_architecture" else float("nan"),
        "prediction_role": "auxiliary_metric" if model_name == "fusion_architecture" else "direct_prediction_baseline",
    }

    pd.DataFrame(history_rows).to_csv(output_dir / f"history_{model_name}.csv", index=False)
    pred_df.to_csv(output_dir / f"predictions_{model_name}.csv", index=False)

    if not fused_df.empty:
        fused_df.to_csv(output_dir / "fused_vectors_window_level.csv", index=False)
        patient_timestamp_df = make_patient_timestamp_fused_vectors(fused_df)
        patient_timestamp_df.to_csv(output_dir / "patient_timestamp_fused_vectors.csv", index=False)

    torch.save(
        {
            "model_name": model_name,
            "model_state_dict": model.state_dict(),
            "best_epoch": best_epoch,
            "summary": summary,
        },
        output_dir / f"checkpoint_{model_name}.pt",
    )

    return summary, pred_df, fused_df


def run_single_experiment(
    args: argparse.Namespace,
    split_seed: int,
    output_dir: Path,
    device: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    set_seed(args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device : {device}")
    print(f"Split seed : {split_seed}")
    print(f"Output dir : {output_dir}")
    print("V6 : une architecture de fusion principale + prédiction normale comparative")

    df_features = load_features_csv(args.features_csv)
    df_demo = load_demographics_csv(args.demographics_csv)

    available_targets = get_target_columns(df_features)
    print(f"Targets disponibles : {available_targets}")

    if args.target not in df_features.columns:
        raise ValueError(f"Target {args.target!r} absente du fichier features.")

    feature_columns = infer_sensor_feature_columns(df_features)
    static_numeric_cols, static_categorical_cols = infer_static_columns(df_demo)

    print(f"Nombre de features temporelles capteurs : {len(feature_columns)}")
    print(f"Colonnes statiques numériques           : {static_numeric_cols}")
    print(f"Colonnes statiques catégorielles        : {static_categorical_cols}")

    participants = sorted(df_features["participant"].astype(str).unique().tolist())
    split = split_patient_ids(
        participants,
        val_ratio=args.patient_val_ratio,
        test_ratio=args.patient_test_ratio,
        seed=split_seed,
    )
    print(f"Split participants : {split.describe()}")
    print(f"  train : {split.train_ids}")
    print(f"  val   : {split.val_ids}")
    print(f"  test  : {split.test_ids}")

    raw_samples_all = build_windows(
        df_features=df_features,
        feature_columns=feature_columns,
        target_col=args.target,
        window_days=args.window_days,
        target_policy=args.target_policy,
        allow_incomplete_windows=args.allow_incomplete_windows,
    )
    print(f"Fenêtres construites avant filtrage : {len(raw_samples_all)}")

    raw_samples, removed_invalid_df, effective_policy = filter_invalid_targets(
        raw_samples_all,
        target_col=args.target,
        policy=args.invalid_target_policy,
    )
    removed_invalid_df.to_csv(output_dir / "removed_invalid_targets.csv", index=False)
    print(
        "Filtrage targets : "
        f"policy={args.invalid_target_policy} (effective={effective_policy}), "
        f"supprimées={len(removed_invalid_df)}, restantes={len(raw_samples)}"
    )

    if not raw_samples:
        raise ValueError("Aucune fenêtre restante après filtrage des targets.")

    time_preproc, static_preproc = fit_preprocessors(
        samples=raw_samples,
        df_demo=df_demo,
        train_participants=split.train_ids,
        feature_columns=feature_columns,
        static_numeric_cols=static_numeric_cols,
        static_categorical_cols=static_categorical_cols,
        add_time_missing_indicators=args.add_time_missing_indicators,
        add_static_missing_indicators=not args.no_static_missing_indicators,
    )

    split_of = {p: "train" for p in split.train_ids}
    split_of.update({p: "val" for p in split.val_ids})
    split_of.update({p: "test" for p in split.test_ids})

    tensor_samples = transform_samples(
        samples=raw_samples,
        df_demo=df_demo,
        time_preproc=time_preproc,
        static_preproc=static_preproc,
        split_of=split_of,
    )

    sample_summary = pd.DataFrame([
        {
            "sample_id": s.sample_id,
            "participant": s.participant,
            "split": s.split,
            "clinical_timestamp": s.clinical_timestamp,
            "window_start": s.time_timestamps[0] if s.time_timestamps else None,
            "window_end": s.time_timestamps[-1] if s.time_timestamps else None,
            "target": s.y,
            "time_shape": str(tuple(s.x_time.shape)),
            "static_shape": str(tuple(s.x_static.shape)),
        }
        for s in tensor_samples
    ])
    sample_summary.to_csv(output_dir / "sample_summary.csv", index=False)

    train_samples = [s for s in tensor_samples if s.split == "train"]
    val_samples = [s for s in tensor_samples if s.split == "val"]
    test_samples = [s for s in tensor_samples if s.split == "test"]

    print(f"Samples train/val/test : {len(train_samples)} / {len(val_samples)} / {len(test_samples)}")
    if not train_samples:
        raise ValueError("Aucun sample train.")

    target_scaler = TargetScaler().fit([s.y for s in train_samples])
    baseline_summary = baseline_train_mean_summary(
        split_seed=split_seed,
        train_y=[s.y for s in train_samples],
        val_y=[s.y for s in val_samples],
        test_y=[s.y for s in test_samples],
    )

    for s in tensor_samples:
        s.y = target_scaler.transform_value(s.y)

    (output_dir / "target_scaler.json").write_text(
        json.dumps({"mean": target_scaler.mean_, "std": target_scaler.std_}, indent=2),
        encoding="utf-8",
    )

    train_samples = [s for s in tensor_samples if s.split == "train"]
    val_samples = [s for s in tensor_samples if s.split == "val"]
    test_samples = [s for s in tensor_samples if s.split == "test"]

    train_loader = DataLoader(
        LLFDataset(train_samples),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )
    val_loader = (
        DataLoader(LLFDataset(val_samples), batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
        if val_samples else None
    )
    test_loader = (
        DataLoader(LLFDataset(test_samples), batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
        if test_samples else None
    )

    split_dict = {
        "train_ids": split.train_ids,
        "val_ids": split.val_ids,
        "test_ids": split.test_ids,
    }
    save_metadata_json(
        output_dir / "metadata.json",
        feature_columns=feature_columns,
        static_numeric_cols=static_numeric_cols,
        static_categorical_cols=static_categorical_cols,
        target_col=args.target,
        window_days=args.window_days,
        split=split_dict,
        time_output_dim=time_preproc.output_dim,
        static_output_dim=static_preproc.output_dim,
        extra={
            "version": "V6",
            "main_objective": "patient_timestamp_fused_vectors",
            "target_policy": args.target_policy,
            "invalid_target_policy": args.invalid_target_policy,
            "invalid_target_policy_effective": effective_policy,
            "n_removed_invalid_targets": int(len(removed_invalid_df)),
            "n_samples": int(len(tensor_samples)),
            "fusion_architecture": (
                "sensor projection -> static context enrichment (GRN-like) -> "
                "LSTM/GRU sequence model -> multi-head temporal attention -> H_fusion[t]"
            ),
            "prediction_role": "auxiliary_metric_for_H_fusion",
            "models_compared": list(args.models),
            "fusion_dim": args.fusion_dim,
            "hidden_dim": args.hidden_dim,
            "attention_heads": args.attention_heads,
            "pooling": args.pooling,
            "normal_prediction": "direct prediction baseline without timestamp-level H_fusion export",
        },
    )

    summaries = [baseline_summary]
    all_predictions: list[pd.DataFrame] = []
    all_fused_vectors: list[pd.DataFrame] = []

    for model_name in args.models:
        print("\n" + "=" * 80)
        print(f"Modèle : {model_name}")
        print("=" * 80)
        set_seed(args.seed)

        summary, pred_df, fused_df = train_model(
            model_name=model_name,
            split_seed=split_seed,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            time_input_dim=time_preproc.output_dim,
            static_input_dim=static_preproc.output_dim,
            args=args,
            device=device,
            output_dir=output_dir,
            target_scaler=target_scaler,
        )
        summaries.append(summary)
        if not pred_df.empty:
            all_predictions.append(pred_df)
        if not fused_df.empty:
            all_fused_vectors.append(fused_df)

    metrics_df = pd.DataFrame(summaries)
    predictions_df = pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()
    fused_vectors_df = pd.concat(all_fused_vectors, ignore_index=True) if all_fused_vectors else pd.DataFrame()

    metrics_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    predictions_df.to_csv(output_dir / "predictions_all_models.csv", index=False)

    if not fused_vectors_df.empty:
        fused_vectors_df.to_csv(output_dir / "fused_vectors_window_level.csv", index=False)
        patient_timestamp_df = make_patient_timestamp_fused_vectors(fused_vectors_df)
        patient_timestamp_df.to_csv(output_dir / "patient_timestamp_fused_vectors.csv", index=False)

    print("\n" + "=" * 80)
    print("Résumé final")
    print("=" * 80)
    print(metrics_df)
    print(f"\nExports dans : {output_dir}")
    print("  - metrics_summary.csv")
    print("  - predictions_all_models.csv")
    print("  - fused_vectors_window_level.csv")
    print("  - patient_timestamp_fused_vectors.csv")
    print("  - sample_summary.csv")
    print("  - metadata.json")

    return metrics_df, predictions_df, fused_vectors_df


def aggregate_multi_seed(all_metrics: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    metric_cols = [
        "train_rmse", "train_mae", "train_r2", "train_pearson",
        "val_rmse", "val_mae", "val_r2", "val_pearson",
        "test_rmse", "test_mae", "test_r2", "test_pearson",
    ]

    rows = []
    for model_name, group in all_metrics.groupby("model", sort=False):
        row = {"model": model_name}
        for col in metric_cols:
            vals = pd.to_numeric(group[col], errors="coerce") if col in group.columns else pd.Series(dtype=float)
            row[f"{col}_mean"] = float(vals.mean()) if len(vals) else float("nan")
            row[f"{col}_std"] = float(vals.std(ddof=1)) if vals.notna().sum() > 1 else float("nan")
            row[f"{col}_min"] = float(vals.min()) if vals.notna().any() else float("nan")
            row[f"{col}_max"] = float(vals.max()) if vals.notna().any() else float("nan")
        rows.append(row)

    agg = pd.DataFrame(rows)
    agg.to_csv(output_dir / "multi_seed_metrics_agg.csv", index=False)
    return agg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MAISON-LLF V6 : vecteurs fusionnés patient/timestamp + prédiction auxiliaire."
    )

    parser.add_argument("--features-csv", type=str, default="data/maison-llf-features.csv")
    parser.add_argument("--demographics-csv", type=str, default="data/maison-llf-demographics.csv")
    parser.add_argument("--target", type=str, default="tug", help="Target : tug, sis, ohs, oks, chairstand, ...")
    parser.add_argument("--target-policy", type=str, default="clinical_day", choices=["clinical_day", "last", "mean", "median"])
    parser.add_argument("--invalid-target-policy", type=str, default="auto", choices=["auto", "none", "nan", "nonpositive"])

    parser.add_argument("--window-days", type=int, default=14)
    parser.add_argument("--allow-incomplete-windows", action="store_true")

    parser.add_argument("--patient-val-ratio", type=float, default=0.2)
    parser.add_argument("--patient-test-ratio", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--split-seeds",
        nargs="+",
        type=int,
        default=None,
        help="Si fourni, lance plusieurs splits participants et agrège les résultats.",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=["fusion_architecture", "normal_prediction"],
        choices=MODEL_CHOICES,
        help="Comparaison principale : fusion_architecture vs normal_prediction.",
    )

    parser.add_argument("--temporal-encoder", type=str, default="lstm", choices=["lstm", "gru", "mean"])
    parser.add_argument("--normal-temporal-encoder", type=str, default="lstm", choices=["lstm", "gru", "mean"])
    parser.add_argument("--normal-pooling", type=str, default="attention", choices=["mean", "last", "attention", "static_attention"])
    parser.add_argument("--normal-sensor-only", action="store_true", help="Le modèle normal ignore x_static.")

    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--static-hidden-dim", type=int, default=32)
    parser.add_argument("--fusion-dim", type=int, default=64)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--pooling", type=str, default="attention", choices=["mean", "last", "attention", "static_attention"])
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=40)
    parser.add_argument("--log-every", type=int, default=20)

    parser.add_argument("--add-time-missing-indicators", action="store_true")
    parser.add_argument("--no-static-missing-indicators", action="store_true")
    parser.add_argument("--no-export-fused-vectors", action="store_true")

    parser.add_argument("--output-dir", type=str, default="outputs_llf_v6")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.num_threads and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    device = resolve_device(args.device)
    base_output_dir = Path(args.output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)

    if args.split_seeds:
        all_metrics: list[pd.DataFrame] = []
        all_predictions: list[pd.DataFrame] = []
        all_fused_window: list[pd.DataFrame] = []
        first_fused_for_main: pd.DataFrame | None = None

        for split_seed in args.split_seeds:
            print("\n" + "#" * 100)
            print(f"EXPÉRIENCE SPLIT-SEED {split_seed}")
            print("#" * 100)

            split_output_dir = base_output_dir / f"split_seed_{split_seed}"
            metrics_df, predictions_df, fused_df = run_single_experiment(
                args,
                split_seed=split_seed,
                output_dir=split_output_dir,
                device=device,
            )
            all_metrics.append(metrics_df)
            if not predictions_df.empty:
                all_predictions.append(predictions_df)
            if not fused_df.empty:
                all_fused_window.append(fused_df)
                if first_fused_for_main is None:
                    first_fused_for_main = fused_df.copy()

        multi_metrics = pd.concat(all_metrics, ignore_index=True)
        multi_metrics.to_csv(base_output_dir / "multi_seed_metrics.csv", index=False)

        if all_predictions:
            pd.concat(all_predictions, ignore_index=True).to_csv(
                base_output_dir / "multi_seed_predictions_all_models.csv",
                index=False,
            )

        if all_fused_window:
            multi_fused_window = pd.concat(all_fused_window, ignore_index=True)
            multi_fused_window.to_csv(
                base_output_dir / "multi_seed_fused_vectors_window_level.csv",
                index=False,
            )

            # Export multi-seed avec split_seed conservé, car les vecteurs appris peuvent varier selon la seed.
            z_cols = sorted([c for c in multi_fused_window.columns if c.startswith("z_")])
            compact_rows = []
            for split_seed, group in multi_fused_window.groupby("split_seed", sort=False):
                clean = make_patient_timestamp_fused_vectors(group)
                if not clean.empty:
                    clean.insert(0, "split_seed", split_seed)
                    compact_rows.append(clean)
            if compact_rows:
                pd.concat(compact_rows, ignore_index=True).to_csv(
                    base_output_dir / "multi_seed_patient_timestamp_fused_vectors.csv",
                    index=False,
                )

            # Export le plus simple pour lecture Excel : première seed, colonnes patient/timestamp/z.
            if first_fused_for_main is not None and not first_fused_for_main.empty:
                main_clean = make_patient_timestamp_fused_vectors(first_fused_for_main)
                main_clean.to_csv(
                    base_output_dir / "patient_timestamp_fused_vectors_MAIN.csv",
                    index=False,
                )

        agg = aggregate_multi_seed(multi_metrics, base_output_dir)

        print("\n" + "=" * 80)
        print("Résumé multi-seeds")
        print("=" * 80)
        print(agg)
        print(f"\nExports multi-seeds : {base_output_dir}")
        print("  - multi_seed_metrics.csv")
        print("  - multi_seed_metrics_agg.csv")
        print("  - patient_timestamp_fused_vectors_MAIN.csv")

    else:
        run_single_experiment(args, split_seed=args.split_seed, output_dir=base_output_dir, device=device)


if __name__ == "__main__":
    main()
