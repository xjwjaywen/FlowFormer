"""Multi-modal embedding layer for FlowFormer."""

import math

import torch
import torch.nn as nn

from ..data.tokenizer import CATEGORICAL_FIELD_VOCAB, CONTINUOUS_FIELDS, FieldType


class FieldEmbedding(nn.Module):
    """Embeds protocol fields with separate handling for categorical vs continuous."""

    def __init__(self, hidden_dim: int, num_field_types: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.field_type_embed = nn.Embedding(num_field_types, hidden_dim)
        self.continuous_proj = nn.Linear(1, hidden_dim)
        self.categorical_embed = nn.Embedding(65536 + 1, hidden_dim, padding_idx=0)

    def forward(
        self,
        field_types: torch.Tensor,    # (B, P, F)
        field_values: torch.Tensor,   # (B, P, F)
        is_continuous: torch.Tensor,  # (B, P, F)
    ) -> torch.Tensor:
        type_emb = self.field_type_embed(field_types)  # (B, P, F, D)

        cont_emb = self.continuous_proj(field_values.unsqueeze(-1))  # (B, P, F, D)
        cat_values = field_values.long().clamp(0, 65535)
        cat_emb = self.categorical_embed(cat_values)  # (B, P, F, D)

        is_cont = is_continuous.unsqueeze(-1).float()
        value_emb = is_cont * cont_emb + (1 - is_cont) * cat_emb

        return type_emb + value_emb  # (B, P, F, D)


class PositionalEncoding(nn.Module):

    def __init__(self, hidden_dim: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        return x + self.pe[:, offset : offset + x.size(1)]


class FlowFormerEmbedding(nn.Module):
    """Complete embedding: field embedding + packet position + field position."""

    def __init__(self, hidden_dim: int, max_packets: int, max_fields: int, num_field_types: int = 64):
        super().__init__()
        self.field_embed = FieldEmbedding(hidden_dim, num_field_types)
        self.packet_pos = PositionalEncoding(hidden_dim, max_packets)
        self.field_pos = PositionalEncoding(hidden_dim, max_fields)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(
        self,
        field_types: torch.Tensor,    # (B, P, F)
        field_values: torch.Tensor,   # (B, P, F)
        is_continuous: torch.Tensor,  # (B, P, F)
    ) -> torch.Tensor:
        B, P, F = field_types.shape

        x = self.field_embed(field_types, field_values, is_continuous)  # (B, P, F, D)

        pkt_pos = self.packet_pos.pe[:, :P, :].unsqueeze(2)   # (1, P, 1, D)
        fld_pos = self.field_pos.pe[:, :F, :].unsqueeze(1)    # (1, 1, F, D)
        x = x + pkt_pos + fld_pos

        x = self.layer_norm(x)
        x = self.dropout(x)
        return x
