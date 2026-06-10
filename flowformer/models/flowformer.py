"""
FlowFormer: Dual-Axis Hierarchical Transformer for Encrypted Traffic.

Architecture:
  Input → FieldEmbedding → [IntraPacketAttn → InterPacketAttn] × N → FlowCLS
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .embedding import FlowFormerEmbedding


class DualAxisTransformerLayer(nn.Module):
    """One layer of dual-axis attention: intra-packet (field axis) then inter-packet (time axis)."""

    def __init__(self, hidden_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()

        # Intra-packet: attention across fields within each packet
        self.intra_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.intra_norm1 = nn.LayerNorm(hidden_dim)
        self.intra_ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.intra_norm2 = nn.LayerNorm(hidden_dim)

        # Inter-packet: attention across packets at each field position
        self.inter_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.inter_norm1 = nn.LayerNorm(hidden_dim)
        self.inter_ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.inter_norm2 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,              # (B, P, F, D)
        field_mask: torch.Tensor,      # (B, P, F) bool, True=valid
        packet_mask: torch.Tensor,     # (B, P) bool, True=valid
    ) -> torch.Tensor:
        B, P, F, D = x.shape

        # --- Intra-packet attention (field axis) ---
        x_flat = x.reshape(B * P, F, D)
        field_key_mask = ~field_mask.reshape(B * P, F)

        residual = x_flat
        x_intra, _ = self.intra_attn(
            x_flat, x_flat, x_flat, key_padding_mask=field_key_mask
        )
        x_flat = self.intra_norm1(residual + x_intra)
        residual = x_flat
        x_flat = self.intra_norm2(residual + self.intra_ff(x_flat))

        x = x_flat.reshape(B, P, F, D)

        # --- Inter-packet attention (time axis) ---
        x_t = x.permute(0, 2, 1, 3).reshape(B * F, P, D)
        pkt_key_mask = ~packet_mask.unsqueeze(1).expand(B, F, P).reshape(B * F, P)

        residual = x_t
        x_inter, _ = self.inter_attn(
            x_t, x_t, x_t, key_padding_mask=pkt_key_mask
        )
        x_t = self.inter_norm1(residual + x_inter)
        residual = x_t
        x_t = self.inter_norm2(residual + self.inter_ff(x_t))

        x = x_t.reshape(B, F, P, D).permute(0, 2, 1, 3)

        return x


class FlowFormerEncoder(nn.Module):

    def __init__(
        self,
        num_layers: int = 6,
        num_heads: int = 8,
        hidden_dim: int = 512,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        max_packets: int = 20,
        max_fields: int = 32,
        num_field_types: int = 64,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_packets = max_packets
        self.max_fields = max_fields

        self.embedding = FlowFormerEmbedding(
            hidden_dim, max_packets, max_fields, num_field_types
        )

        self.layers = nn.ModuleList([
            DualAxisTransformerLayer(hidden_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        self.flow_cls = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.flow_pool_attn = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        field_types: torch.Tensor,    # (B, P, F)
        field_values: torch.Tensor,   # (B, P, F)
        is_continuous: torch.Tensor,  # (B, P, F)
        attention_mask: torch.Tensor, # (B, P, F)
        packet_mask: torch.Tensor,    # (B, P)
    ) -> dict[str, torch.Tensor]:
        x = self.embedding(field_types, field_values, is_continuous)  # (B, P, F, D)

        for layer in self.layers:
            x = layer(x, attention_mask, packet_mask)

        # Pool over fields per packet → (B, P, D)
        field_weights = self.flow_pool_attn(x).squeeze(-1)  # (B, P, F)
        field_weights = field_weights.masked_fill(~attention_mask, -1e9)
        field_weights = F.softmax(field_weights, dim=-1).unsqueeze(-1)
        packet_repr = (x * field_weights).sum(dim=2)  # (B, P, D)

        # Pool over packets → (B, D)
        pkt_mask_expanded = packet_mask.unsqueeze(-1).float()
        flow_repr = (packet_repr * pkt_mask_expanded).sum(dim=1)
        flow_repr = flow_repr / pkt_mask_expanded.sum(dim=1).clamp(min=1)

        return {
            "token_repr": x,           # (B, P, F, D)
            "packet_repr": packet_repr, # (B, P, D)
            "flow_repr": flow_repr,     # (B, D)
        }


class FlowFormerForPretraining(nn.Module):

    def __init__(self, encoder: FlowFormerEncoder, num_field_types: int = 64):
        super().__init__()
        self.encoder = encoder
        D = encoder.hidden_dim

        # MFP head: predict masked field type and value
        self.mfp_type_head = nn.Linear(D, num_field_types)
        self.mfp_value_head = nn.Linear(D, 1)

        # BCD head: 3-way classification on flow pairs
        self.bcd_head = nn.Sequential(
            nn.Linear(D * 2, D),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(D, 3),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        outputs = self.encoder(
            batch["field_types"],
            batch["field_values"],
            batch["is_continuous"],
            batch["attention_mask"],
            batch["packet_mask"],
        )

        losses = {}

        # --- MFP loss ---
        if "masked_positions" in batch:
            token_repr = outputs["token_repr"]  # (B, P, F, D)
            mask = batch["masked_positions"]     # (B, P, F)
            masked_repr = token_repr[mask]       # (N_masked, D)

            type_logits = self.mfp_type_head(masked_repr)
            type_targets = batch["mask_type_targets"][mask]
            loss_type = F.cross_entropy(type_logits, type_targets)

            value_preds = self.mfp_value_head(masked_repr).squeeze(-1)
            value_targets = batch["mask_targets"][mask]
            loss_value = F.mse_loss(value_preds, value_targets)

            losses["mfp_type"] = loss_type
            losses["mfp_value"] = loss_value
            losses["mfp"] = loss_type + loss_value

        # --- BCD loss ---
        if "neg_field_types" in batch:
            flow_repr = outputs["flow_repr"]  # (B, D)

            neg_outputs = self.encoder(
                batch["neg_field_types"],
                batch["neg_field_values"],
                batch["neg_is_continuous"],
                batch["neg_attention_mask"],
                batch["neg_packet_mask"],
            )
            neg_flow_repr = neg_outputs["flow_repr"]  # (B, D)

            pair_repr = torch.cat([flow_repr, neg_flow_repr], dim=-1)
            bcd_logits = self.bcd_head(pair_repr)
            bcd_labels = batch["bcd_label"]
            losses["bcd"] = F.cross_entropy(bcd_logits, bcd_labels)

        return {
            "losses": losses,
            "outputs": outputs,
        }


class FlowFormerForClassification(nn.Module):

    def __init__(self, encoder: FlowFormerEncoder, num_classes: int, frozen_encoder: bool = False):
        super().__init__()
        self.encoder = encoder
        self.frozen_encoder = frozen_encoder

        if frozen_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(encoder.hidden_dim, encoder.hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(encoder.hidden_dim, num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.frozen_encoder:
            with torch.no_grad():
                outputs = self.encoder(
                    batch["field_types"],
                    batch["field_values"],
                    batch["is_continuous"],
                    batch["attention_mask"],
                    batch["packet_mask"],
                )
        else:
            outputs = self.encoder(
                batch["field_types"],
                batch["field_values"],
                batch["is_continuous"],
                batch["attention_mask"],
                batch["packet_mask"],
            )

        flow_repr = outputs["flow_repr"]
        logits = self.classifier(flow_repr)

        result = {"logits": logits, "flow_repr": flow_repr}

        if "label" in batch:
            result["loss"] = F.cross_entropy(logits, batch["label"])

        return result
