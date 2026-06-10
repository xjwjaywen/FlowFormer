"""Fine-tuning and evaluation loop."""

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from ..data.dataset import FlowDataset
from ..data.pcap_parser import Flow, per_flow_split
from ..data.tokenizer import ProtocolAwareTokenizer
from ..models.flowformer import FlowFormerEncoder, FlowFormerForClassification


def load_encoder(config: dict, device: torch.device) -> FlowFormerEncoder:
    mc = config["model"]
    encoder = FlowFormerEncoder(
        num_layers=mc["num_layers"],
        num_heads=mc["num_heads"],
        hidden_dim=mc["hidden_dim"],
        ff_dim=mc["ff_dim"],
        dropout=mc["dropout"],
        max_packets=mc["max_packets"],
        max_fields=mc["max_fields"],
        num_field_types=mc["num_field_types"],
    )

    pretrained_path = mc.get("pretrained_path")
    if pretrained_path and os.path.exists(pretrained_path):
        ckpt = torch.load(pretrained_path, map_location=device, weights_only=True)
        encoder.load_state_dict(ckpt["encoder_state_dict"])
        print(f"Loaded pre-trained encoder from {pretrained_path}")
    else:
        print("No pre-trained weights loaded, training from scratch")

    return encoder


def evaluate(
    model: FlowFormerForClassification,
    dataloader: DataLoader,
    device: torch.device,
) -> dict:
    model.eval()
    all_preds, all_labels, all_losses = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            result = model(batch)
            logits = result["logits"]
            preds = logits.argmax(dim=-1).cpu().numpy()
            labels = batch["label"].cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels)
            if "loss" in result:
                all_losses.append(result["loss"].item())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    return {
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "f1_weighted": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
        "loss": np.mean(all_losses) if all_losses else 0.0,
        "report": classification_report(
            all_labels, all_preds, zero_division=0, output_dict=True
        ),
    }


def finetune(
    flows: list[Flow],
    config: dict,
    device: torch.device,
):
    fc = config["finetune"]
    mc = config["model"]
    oc = config["output"]

    os.makedirs(oc["dir"], exist_ok=True)

    train_flows, test_flows = per_flow_split(
        flows, train_ratio=config["data"]["train_ratio"]
    )
    print(f"Train flows: {len(train_flows)}, Test flows: {len(test_flows)}")

    tokenizer = ProtocolAwareTokenizer(
        max_packets=mc["max_packets"], max_fields=mc["max_fields"]
    )

    train_dataset = FlowDataset(train_flows, tokenizer)
    label_map = train_dataset.label_map
    test_dataset = FlowDataset(test_flows, tokenizer, label_map=label_map)

    print(f"Classes: {len(label_map)} → {list(label_map.keys())[:10]}...")

    train_loader = DataLoader(
        train_dataset,
        batch_size=fc["batch_size"],
        shuffle=True,
        num_workers=config["data"]["num_workers"],
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=fc["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"],
        pin_memory=True,
    )

    encoder = load_encoder(config, device)
    model = FlowFormerForClassification(
        encoder, num_classes=len(label_map), frozen_encoder=fc["frozen_encoder"]
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {trainable:,} trainable / {total:,} total")
    print(f"Frozen encoder: {fc['frozen_encoder']}")

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=fc["learning_rate"],
        weight_decay=fc["weight_decay"],
    )

    total_steps = fc["max_epochs"] * len(train_loader)
    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=fc["warmup_steps"])
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - fc["warmup_steps"]))
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[fc["warmup_steps"]])

    writer = SummaryWriter(oc["dir"])

    best_f1 = 0.0
    patience_counter = 0

    for epoch in range(1, fc["max_epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            result = model(batch)
            loss = result["loss"]

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)

        metrics = evaluate(model, test_loader, device)

        print(
            f"Epoch {epoch}/{fc['max_epochs']} | "
            f"loss={avg_loss:.4f} | "
            f"acc={metrics['accuracy']:.4f} | "
            f"f1_macro={metrics['f1_macro']:.4f} | "
            f"f1_weighted={metrics['f1_weighted']:.4f}"
        )

        writer.add_scalar("finetune/loss", avg_loss, epoch)
        writer.add_scalar("finetune/accuracy", metrics["accuracy"], epoch)
        writer.add_scalar("finetune/f1_macro", metrics["f1_macro"], epoch)

        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "metrics": metrics,
                "label_map": label_map,
                "config": config,
            }, os.path.join(oc["dir"], "best_model.pt"))
            print(f"  → New best F1: {best_f1:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= fc["patience"]:
                print(f"Early stopping at epoch {epoch}")
                break

    writer.close()
    print(f"\nBest F1 (macro): {best_f1:.4f}")
    return best_f1
