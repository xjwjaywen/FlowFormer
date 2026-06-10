"""Run baseline models (Random Forest, etc.)."""

import argparse

import yaml

from flowformer.baselines.random_forest import run_random_forest
from flowformer.data.pcap_parser import load_labeled_dataset, per_flow_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/finetune.yaml")
    parser.add_argument("--method", default="rf", choices=["rf"])
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    data_dir = config["data"]["data_dir"]
    flows = load_labeled_dataset(data_dir, max_packets_per_flow=config["data"]["max_flow_len"])
    print(f"Loaded {len(flows)} labeled flows")

    train_flows, test_flows = per_flow_split(
        flows, train_ratio=config["data"]["train_ratio"]
    )
    print(f"Train: {len(train_flows)}, Test: {len(test_flows)}")

    if args.method == "rf":
        results = run_random_forest(train_flows, test_flows)

    print(f"\n=== Final Results ({args.method}) ===")
    print(f"Accuracy:   {results['accuracy']:.4f}")
    print(f"F1 (macro): {results['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
