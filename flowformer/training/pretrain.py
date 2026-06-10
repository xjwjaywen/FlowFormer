"""Pre-training loop for FlowFormer."""

import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from ..data.dataset import CombinedPretrainDataset
from ..data.pcap_parser import Flow
from ..data.tokenizer import ProtocolAwareTokenizer
from ..models.flowformer import FlowFormerEncoder, FlowFormerForPretraining


def build_pretrain_model(config: dict) -> FlowFormerForPretraining:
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
    return FlowFormerForPretraining(encoder, num_field_types=mc["num_field_types"])


def pretrain(
    model: FlowFormerForPretraining,
    flows: list[Flow],
    config: dict,
    device: torch.device,
):
    pc = config["pretrain"]
    oc = config["output"]
    mc = config["model"]

    os.makedirs(oc["checkpoint_dir"], exist_ok=True)

    tokenizer = ProtocolAwareTokenizer(
        max_packets=mc["max_packets"], max_fields=mc["max_fields"]
    )
    dataset = CombinedPretrainDataset(
        flows, tokenizer, mask_ratio=pc["mask_ratio"]
    )
    dataloader = DataLoader(
        dataset,
        batch_size=pc["batch_size"],
        shuffle=True,
        num_workers=config["data"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )

    model = model.to(device)
    optimizer = AdamW(
        model.parameters(), lr=pc["learning_rate"], weight_decay=pc["weight_decay"]
    )

    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=pc["warmup_steps"])
    cosine = CosineAnnealingLR(optimizer, T_max=pc["max_steps"] - pc["warmup_steps"])
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[pc["warmup_steps"]])

    writer = SummaryWriter(oc["dir"])

    loss_weights = pc["loss_weights"]
    model.train()
    global_step = 0
    epoch = 0

    while global_step < pc["max_steps"]:
        epoch += 1
        for batch in dataloader:
            if global_step >= pc["max_steps"]:
                break

            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            result = model(batch)
            losses = result["losses"]

            total_loss = (
                loss_weights["mfp"] * losses.get("mfp", 0.0)
                + loss_weights["bcd"] * losses.get("bcd", 0.0)
            )

            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1

            if global_step % pc["log_every"] == 0:
                lr = optimizer.param_groups[0]["lr"]
                log_msg = f"step={global_step} loss={total_loss.item():.4f}"
                for k, v in losses.items():
                    val = v.item() if isinstance(v, torch.Tensor) else v
                    log_msg += f" {k}={val:.4f}"
                    writer.add_scalar(f"pretrain/{k}", val, global_step)
                log_msg += f" lr={lr:.2e}"
                writer.add_scalar("pretrain/lr", lr, global_step)
                writer.add_scalar("pretrain/total_loss", total_loss.item(), global_step)
                print(log_msg)

            if global_step % pc["save_every"] == 0:
                ckpt_path = os.path.join(
                    oc["checkpoint_dir"], f"step_{global_step}.pt"
                )
                torch.save({
                    "step": global_step,
                    "model_state_dict": model.state_dict(),
                    "encoder_state_dict": model.encoder.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                }, ckpt_path)
                print(f"Saved checkpoint: {ckpt_path}")

    # Save final
    final_path = os.path.join(oc["checkpoint_dir"], "best.pt")
    torch.save({
        "step": global_step,
        "model_state_dict": model.state_dict(),
        "encoder_state_dict": model.encoder.state_dict(),
        "config": config,
    }, final_path)
    print(f"Pre-training complete. Final model: {final_path}")
    writer.close()
