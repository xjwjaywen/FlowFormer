"""Pre-training entry point."""

import argparse
import glob
import os

import torch
import yaml

from flowformer.data.pcap_parser import parse_pcap
from flowformer.training.pretrain import build_pretrain_model, pretrain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pretrain.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device(args.device)
    print(f"Device: {device}")

    # Load pre-training data (unlabeled pcaps)
    data_dir = config["data"]["train_dir"]
    pcap_files = glob.glob(os.path.join(data_dir, "**/*.pcap*"), recursive=True)
    print(f"Found {len(pcap_files)} pcap files in {data_dir}")

    all_flows = []
    for pcap_file in pcap_files:
        try:
            flows = parse_pcap(pcap_file, max_packets_per_flow=config["data"]["max_flow_len"])
            all_flows.extend(flows)
            print(f"  {pcap_file}: {len(flows)} flows")
        except Exception as e:
            print(f"  {pcap_file}: FAILED ({e})")

    print(f"Total flows for pre-training: {len(all_flows)}")

    if len(all_flows) == 0:
        print("No flows found. Please place pcap files in data/pretrain/")
        return

    model = build_pretrain_model(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    pretrain(model, all_flows, config, device)


if __name__ == "__main__":
    main()
