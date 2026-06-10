"""PyTorch datasets for pre-training and fine-tuning."""

import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .pcap_parser import Flow
from .tokenizer import ProtocolAwareTokenizer, TokenizedFlow


class FlowDataset(Dataset):
    """Dataset for fine-tuning / evaluation with labels."""

    def __init__(
        self,
        flows: list[Flow],
        tokenizer: ProtocolAwareTokenizer,
        label_map: Optional[dict[str, int]] = None,
    ):
        self.tokenizer = tokenizer
        self.flows = flows

        if label_map is None:
            labels = sorted(set(f.label for f in flows if f.label))
            self.label_map = {l: i for i, l in enumerate(labels)}
        else:
            self.label_map = label_map

        self.num_classes = len(self.label_map)

    def __len__(self):
        return len(self.flows)

    def __getitem__(self, idx):
        flow = self.flows[idx]
        tokenized = self.tokenizer.tokenize_flow(
            flow.packets, flow.directions, flow.timestamps
        )

        item = {
            "field_types": torch.tensor(tokenized.field_types, dtype=torch.long),
            "field_values": torch.tensor(tokenized.field_values, dtype=torch.float),
            "is_continuous": torch.tensor(tokenized.is_continuous, dtype=torch.bool),
            "attention_mask": torch.tensor(tokenized.attention_mask, dtype=torch.bool),
            "packet_mask": torch.tensor(tokenized.packet_mask, dtype=torch.bool),
        }

        if flow.label and flow.label in self.label_map:
            item["label"] = torch.tensor(self.label_map[flow.label], dtype=torch.long)

        return item


class PretrainDataset(Dataset):
    """Dataset for self-supervised pre-training."""

    def __init__(
        self,
        flows: list[Flow],
        tokenizer: ProtocolAwareTokenizer,
        mask_ratio: float = 0.3,
    ):
        self.flows = flows
        self.tokenizer = tokenizer
        self.mask_ratio = mask_ratio

    def __len__(self):
        return len(self.flows)

    def __getitem__(self, idx):
        flow = self.flows[idx]
        tokenized = self.tokenizer.tokenize_flow(
            flow.packets, flow.directions, flow.timestamps
        )

        field_types = torch.tensor(tokenized.field_types, dtype=torch.long)
        field_values = torch.tensor(tokenized.field_values, dtype=torch.float)
        is_continuous = torch.tensor(tokenized.is_continuous, dtype=torch.bool)
        attention_mask = torch.tensor(tokenized.attention_mask, dtype=torch.bool)
        packet_mask = torch.tensor(tokenized.packet_mask, dtype=torch.bool)

        mask_targets = field_values.clone()
        mask_type_targets = field_types.clone()

        masked_positions = torch.zeros_like(attention_mask)
        for i in range(tokenized.num_packets):
            active = attention_mask[i].nonzero(as_tuple=True)[0]
            if len(active) == 0:
                continue
            n_mask = max(1, int(len(active) * self.mask_ratio))
            perm = torch.randperm(len(active))[:n_mask]
            mask_idx = active[perm]
            masked_positions[i, mask_idx] = True
            field_values[i, mask_idx] = 0.0
            field_types[i, mask_idx] = 0

        return {
            "field_types": field_types,
            "field_values": field_values,
            "is_continuous": is_continuous,
            "attention_mask": attention_mask,
            "packet_mask": packet_mask,
            "masked_positions": masked_positions,
            "mask_targets": mask_targets,
            "mask_type_targets": mask_type_targets,
        }


class BurstContrastiveDataset(Dataset):
    """Wraps FlowDataset to produce pairs for Burst Contrastive Discrimination."""

    def __init__(
        self,
        flows: list[Flow],
        tokenizer: ProtocolAwareTokenizer,
    ):
        self.flows = flows
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.flows)

    def __getitem__(self, idx):
        flow = self.flows[idx]
        n = len(flow.packets)
        tokenized = self.tokenizer.tokenize_flow(
            flow.packets, flow.directions, flow.timestamps
        )

        label_type = np.random.randint(0, 3)

        if label_type == 0:
            # same flow, adjacent bursts
            bcd_label = 0
        elif label_type == 1:
            # same flow, reversed direction
            bcd_label = 1
        else:
            # different flow
            neg_idx = np.random.randint(0, len(self.flows))
            while neg_idx == idx:
                neg_idx = np.random.randint(0, len(self.flows))
            bcd_label = 2

        return {
            "field_types": torch.tensor(tokenized.field_types, dtype=torch.long),
            "field_values": torch.tensor(tokenized.field_values, dtype=torch.float),
            "is_continuous": torch.tensor(tokenized.is_continuous, dtype=torch.bool),
            "attention_mask": torch.tensor(tokenized.attention_mask, dtype=torch.bool),
            "packet_mask": torch.tensor(tokenized.packet_mask, dtype=torch.bool),
            "bcd_label": torch.tensor(bcd_label, dtype=torch.long),
        }


class CombinedPretrainDataset(Dataset):
    """Combines MFP and BCD objectives into a single dataset."""

    def __init__(
        self,
        flows: list[Flow],
        tokenizer: ProtocolAwareTokenizer,
        mask_ratio: float = 0.3,
    ):
        self.flows = flows
        self.tokenizer = tokenizer
        self.mask_ratio = mask_ratio
        self.rng = np.random.RandomState(42)

    def __len__(self):
        return len(self.flows)

    def _get_negative_flow(self, idx: int) -> TokenizedFlow:
        neg_idx = self.rng.randint(0, len(self.flows))
        while neg_idx == idx:
            neg_idx = self.rng.randint(0, len(self.flows))
        neg_flow = self.flows[neg_idx]
        return self.tokenizer.tokenize_flow(
            neg_flow.packets, neg_flow.directions, neg_flow.timestamps
        )

    def __getitem__(self, idx):
        flow = self.flows[idx]
        tokenized = self.tokenizer.tokenize_flow(
            flow.packets, flow.directions, flow.timestamps
        )

        field_types = torch.tensor(tokenized.field_types, dtype=torch.long)
        field_values = torch.tensor(tokenized.field_values, dtype=torch.float)
        is_continuous = torch.tensor(tokenized.is_continuous, dtype=torch.bool)
        attention_mask = torch.tensor(tokenized.attention_mask, dtype=torch.bool)
        packet_mask = torch.tensor(tokenized.packet_mask, dtype=torch.bool)

        # --- MFP: Masked Field Prediction ---
        mask_targets = field_values.clone()
        mask_type_targets = field_types.clone()
        masked_positions = torch.zeros_like(attention_mask)

        for i in range(tokenized.num_packets):
            active = attention_mask[i].nonzero(as_tuple=True)[0]
            if len(active) == 0:
                continue
            n_mask = max(1, int(len(active) * self.mask_ratio))
            perm = torch.randperm(len(active))[:n_mask]
            mask_idx = active[perm]
            masked_positions[i, mask_idx] = True
            field_values[i, mask_idx] = 0.0
            field_types[i, mask_idx] = 0

        # --- BCD: Burst Contrastive Discrimination ---
        bcd_type = self.rng.randint(0, 3)
        if bcd_type == 0:
            bcd_label = 0  # same flow
        elif bcd_type == 1:
            bcd_label = 1  # same flow reversed
        else:
            bcd_label = 2  # different flow

        neg_tokenized = self._get_negative_flow(idx)

        return {
            "field_types": field_types,
            "field_values": field_values,
            "is_continuous": is_continuous,
            "attention_mask": attention_mask,
            "packet_mask": packet_mask,
            "masked_positions": masked_positions,
            "mask_targets": mask_targets,
            "mask_type_targets": mask_type_targets,
            "bcd_label": torch.tensor(bcd_label, dtype=torch.long),
            "neg_field_types": torch.tensor(
                neg_tokenized.field_types, dtype=torch.long
            ),
            "neg_field_values": torch.tensor(
                neg_tokenized.field_values, dtype=torch.float
            ),
            "neg_attention_mask": torch.tensor(
                neg_tokenized.attention_mask, dtype=torch.bool
            ),
            "neg_packet_mask": torch.tensor(
                neg_tokenized.packet_mask, dtype=torch.bool
            ),
            "neg_is_continuous": torch.tensor(
                neg_tokenized.is_continuous, dtype=torch.bool
            ),
        }
