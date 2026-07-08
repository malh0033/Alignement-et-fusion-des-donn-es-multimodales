"""
models.py -- MAISON-LLF V6

But de la V6
------------
La V6 correspond à la logique du stage : une seule architecture principale
produit une représentation temporelle alignée/fusionnée, puis la prédiction
clinique sert seulement de tâche auxiliaire pour évaluer cette représentation.

Architecture principale : FusionArchitectureModel
    x_time, x_static
        -> projection capteurs par timestamp
        -> enrichissement par contexte statique, inspiré GRN/FiLM
        -> modélisation séquentielle LSTM/GRU
        -> attention temporelle Multi-Head Self-Attention
        -> H_fusion[t] pour chaque timestamp t
        -> pooling attentionnel simple
        -> y_pred auxiliaire

Comparaison : NormalPredictionModel
    modèle prédictif direct sans export de H_fusion. Il utilise les données
    prétraitées pour prédire le score, mais ne construit pas de représentation
    fusionnée timestamp par timestamp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn


TemporalEncoderType = Literal["lstm", "gru", "mean"]
PoolingMode = Literal["mean", "last", "attention", "static_attention"]


@dataclass
class FusionModelConfig:
    time_input_dim: int
    static_input_dim: int
    hidden_dim: int = 64
    static_hidden_dim: int = 32
    fusion_dim: int = 64
    temporal_encoder: TemporalEncoderType = "lstm"
    pooling: PoolingMode = "attention"
    attention_heads: int = 4
    dropout: float = 0.1


@dataclass
class NormalModelConfig:
    time_input_dim: int
    static_input_dim: int
    hidden_dim: int = 64
    static_hidden_dim: int = 32
    temporal_encoder: TemporalEncoderType = "lstm"
    pooling: PoolingMode = "attention"
    dropout: float = 0.1
    use_static: bool = True


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.1, final_relu: bool = True):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        ]
        if final_relu:
            layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TemporalPooling(nn.Module):
    """
    Transforme une séquence [B, T, D] en un vecteur [B, D].

    La prédiction n'est pas l'objectif principal : ce pooling sert seulement à
    évaluer H_fusion ou la séquence temporelle normale par une tâche supervisée.
    """

    def __init__(self, input_dim: int, static_dim: int | None = None, mode: PoolingMode = "attention"):
        super().__init__()
        self.mode = mode
        self.score = nn.Linear(input_dim, 1)
        self.static_query = nn.Linear(static_dim, input_dim) if static_dim is not None else None
        self.static_score = nn.Linear(input_dim, 1)

    def forward(self, h: torch.Tensor, z_static: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # h : [B, T, D]
        B, T, _ = h.shape

        if self.mode == "last":
            alpha = torch.zeros((B, T), dtype=h.dtype, device=h.device)
            alpha[:, -1] = 1.0
            return h[:, -1, :], alpha

        if self.mode == "mean":
            alpha = torch.full((B, T), 1.0 / max(T, 1), dtype=h.dtype, device=h.device)
            return torch.sum(h * alpha.unsqueeze(-1), dim=1), alpha

        if self.mode == "static_attention":
            if z_static is None or self.static_query is None:
                raise ValueError("static_attention nécessite z_static et static_dim.")
            q = self.static_query(z_static).unsqueeze(1)  # [B, 1, D]
            scores = self.static_score(torch.tanh(h + q)).squeeze(-1)
        else:
            scores = self.score(torch.tanh(h)).squeeze(-1)

        alpha = torch.softmax(scores, dim=1)
        z = torch.sum(h * alpha.unsqueeze(-1), dim=1)
        return z, alpha


class StaticContextGRN(nn.Module):
    """
    Enrichissement par contexte statique, inspiré de l'idée GRN/TFT.

    Pour chaque timestamp t :
        h_sensor[t] + z_static -> transformation non linéaire -> gate -> h_context[t]

    Ce bloc ne produit pas encore la sortie finale. Il contextualise les
    représentations capteurs avant la modélisation séquentielle.
    """

    def __init__(self, hidden_dim: int, static_dim: int, dropout: float = 0.1):
        super().__init__()
        input_dim = hidden_dim + static_dim
        self.transform = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h_sensor: torch.Tensor, z_static: torch.Tensor) -> torch.Tensor:
        B, T, _ = h_sensor.shape
        z_rep = z_static.unsqueeze(1).expand(B, T, -1)
        x = torch.cat([h_sensor, z_rep], dim=-1)
        transformed = self.transform(x)
        gate = self.gate(x)
        return self.norm(h_sensor + gate * transformed)


class FusionArchitectureModel(nn.Module):
    """
    Architecture principale du stage.

    Entrées :
        x_time   : [B, T, F_time]
        x_static : [B, F_static]

    Sorties :
        h_fused               : [B, T, fusion_dim]
        prediction            : [B, 1]
        prediction_attention  : [B, T]
        temporal_attention    : [B, T, T] si Multi-Head Attention active
    """

    def __init__(self, config: FusionModelConfig):
        super().__init__()
        self.config = config

        if config.time_input_dim <= 0:
            raise ValueError("time_input_dim doit être > 0.")
        if config.static_input_dim <= 0:
            raise ValueError("static_input_dim doit être > 0.")
        if config.attention_heads < 1:
            raise ValueError("attention_heads doit être >= 1.")
        if config.hidden_dim % config.attention_heads != 0:
            raise ValueError("hidden_dim doit être divisible par attention_heads pour MultiheadAttention.")

        self.static_encoder = MLP(
            input_dim=config.static_input_dim,
            hidden_dim=max(config.static_hidden_dim, 8),
            output_dim=config.static_hidden_dim,
            dropout=config.dropout,
        )
        self.sensor_projection = nn.Sequential(
            nn.Linear(config.time_input_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )
        self.context_enrichment = StaticContextGRN(
            hidden_dim=config.hidden_dim,
            static_dim=config.static_hidden_dim,
            dropout=config.dropout,
        )

        if config.temporal_encoder == "lstm":
            self.sequence_model = nn.LSTM(
                input_size=config.hidden_dim,
                hidden_size=config.hidden_dim,
                batch_first=True,
            )
            self.static_to_h0 = nn.Linear(config.static_hidden_dim, config.hidden_dim)
            self.static_to_c0 = nn.Linear(config.static_hidden_dim, config.hidden_dim)
        elif config.temporal_encoder == "gru":
            self.sequence_model = nn.GRU(
                input_size=config.hidden_dim,
                hidden_size=config.hidden_dim,
                batch_first=True,
            )
            self.static_to_h0 = nn.Linear(config.static_hidden_dim, config.hidden_dim)
            self.static_to_c0 = None
        elif config.temporal_encoder == "mean":
            self.sequence_model = None
            self.static_to_h0 = None
            self.static_to_c0 = None
            self.local_sequence_mlp = nn.Sequential(
                nn.Linear(config.hidden_dim, config.hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, config.hidden_dim),
                nn.ReLU(),
            )
        else:
            raise ValueError(f"temporal_encoder inconnu : {config.temporal_encoder}")

        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(config.hidden_dim)
        self.attention_dropout = nn.Dropout(config.dropout)

        self.fusion_projection = nn.Sequential(
            nn.Linear(config.hidden_dim, config.fusion_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.fusion_dim, config.fusion_dim),
            nn.ReLU(),
        )

        self.prediction_pool = TemporalPooling(
            input_dim=config.fusion_dim,
            static_dim=config.static_hidden_dim,
            mode=config.pooling,
        )
        self.prediction_head = nn.Sequential(
            nn.Linear(config.fusion_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )

    def _initial_state_from_static(self, z_static: torch.Tensor):
        h0 = torch.tanh(self.static_to_h0(z_static)).unsqueeze(0)
        if self.config.temporal_encoder == "lstm":
            c0 = torch.tanh(self.static_to_c0(z_static)).unsqueeze(0)
            return h0, c0
        return h0

    def encode_sequence(self, h_context: torch.Tensor, z_static: torch.Tensor) -> torch.Tensor:
        if self.config.temporal_encoder == "mean":
            return self.local_sequence_mlp(h_context)

        if self.config.temporal_encoder == "lstm":
            h_seq, _ = self.sequence_model(h_context, self._initial_state_from_static(z_static))
            return h_seq

        if self.config.temporal_encoder == "gru":
            h_seq, _ = self.sequence_model(h_context, self._initial_state_from_static(z_static))
            return h_seq

        raise ValueError(f"temporal_encoder inconnu : {self.config.temporal_encoder}")

    def forward(self, x_time: torch.Tensor, x_static: torch.Tensor) -> dict[str, torch.Tensor]:
        z_static = self.static_encoder(x_static)                  # [B, S]
        h_sensor = self.sensor_projection(x_time)                 # [B, T, H]
        h_context = self.context_enrichment(h_sensor, z_static)    # [B, T, H]
        h_seq = self.encode_sequence(h_context, z_static)          # [B, T, H]

        h_attn, attn_weights = self.temporal_attention(
            h_seq,
            h_seq,
            h_seq,
            need_weights=True,
            average_attn_weights=True,
        )
        h_attn = self.attention_norm(h_seq + self.attention_dropout(h_attn))
        h_fused = self.fusion_projection(h_attn)                   # [B, T, D]

        z_window, pred_alpha = self.prediction_pool(h_fused, z_static=z_static)
        y_pred = self.prediction_head(z_window)

        return {
            "prediction": y_pred,
            "h_fused": h_fused,
            "z_static": z_static,
            "h_sensor": h_sensor,
            "h_context": h_context,
            "h_sequence": h_seq,
            "z_window": z_window,
            "prediction_attention": pred_alpha,
            "temporal_attention": attn_weights,
        }


class NormalPredictionModel(nn.Module):
    """
    Comparaison prédictive normale sans production de H_fusion.

    Ce modèle prédit directement le score clinique à partir des entrées
    prétraitées. Il peut utiliser x_time et x_static, mais il ne produit pas
    une représentation fusionnée par timestamp exploitable comme sortie de stage.
    """

    def __init__(self, config: NormalModelConfig):
        super().__init__()
        self.config = config

        if config.static_input_dim <= 0:
            raise ValueError("static_input_dim doit être > 0.")

        self.static_encoder = MLP(
            input_dim=config.static_input_dim,
            hidden_dim=max(config.static_hidden_dim, 8),
            output_dim=config.static_hidden_dim,
            dropout=config.dropout,
        )

        if config.temporal_encoder == "lstm":
            self.time_encoder = nn.LSTM(
                input_size=config.time_input_dim,
                hidden_size=config.hidden_dim,
                batch_first=True,
            )
            time_out_dim = config.hidden_dim
        elif config.temporal_encoder == "gru":
            self.time_encoder = nn.GRU(
                input_size=config.time_input_dim,
                hidden_size=config.hidden_dim,
                batch_first=True,
            )
            time_out_dim = config.hidden_dim
        elif config.temporal_encoder == "mean":
            self.time_encoder = None
            self.time_local = nn.Sequential(
                nn.Linear(config.time_input_dim, config.hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, config.hidden_dim),
                nn.ReLU(),
            )
            time_out_dim = config.hidden_dim
        else:
            raise ValueError(f"temporal_encoder inconnu : {config.temporal_encoder}")

        self.pool = TemporalPooling(
            input_dim=time_out_dim,
            static_dim=config.static_hidden_dim if config.use_static else None,
            mode=config.pooling,
        )

        head_in = time_out_dim + (config.static_hidden_dim if config.use_static else 0)
        self.prediction_head = nn.Sequential(
            nn.Linear(head_in, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(self, x_time: torch.Tensor, x_static: torch.Tensor) -> dict[str, torch.Tensor]:
        z_static = self.static_encoder(x_static)

        if self.config.temporal_encoder == "mean":
            h_time = self.time_local(x_time)
        else:
            h_time, _ = self.time_encoder(x_time)

        z_time, alpha = self.pool(h_time, z_static=z_static if self.config.use_static else None)

        if self.config.use_static:
            z = torch.cat([z_time, z_static], dim=-1)
        else:
            z = z_time

        y_pred = self.prediction_head(z)
        return {
            "prediction": y_pred,
            "z_time": z_time,
            "z_static": z_static,
            "prediction_attention": alpha,
        }
