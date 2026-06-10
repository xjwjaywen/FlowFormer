"""Fine-tuning and evaluation entry point."""

import argparse

import torch
import yaml

from flowformer.data.pcap_parser import load_labeled_dataset
from flowformer.training.finetune import finetune


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/finetune.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--frozen", action="store_true", help="Frozen encoder evaluation")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.frozen:
        config["finetune"]["frozen_encoder"] = True
        print("=== FROZEN ENCODER EVALUATION ===")

    device = torch.device(args.device)
    print(f"Device: {device}")

    data_dir = config["data"]["data_dir"]
    flows = load_labeled_dataset(data_dir, max_packets_per_flow=config["data"]["max_flow_len"])
    print(f"Loaded {len(flows)} labeled flows")

    labels = set(f.label for f in flows)
    print(f"Classes ({len(labels)}): {sorted(labels)[:10]}...")

    finetune(flows, config, device)


if __name__ == "__main__":
    main()
