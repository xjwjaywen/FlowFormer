"""Full evaluation pipeline: frozen + unfrozen + baseline comparison."""

import argparse
import json
import os

import torch
import yaml

from flowformer.baselines.random_forest import run_random_forest
from flowformer.data.pcap_parser import load_labeled_dataset, per_flow_split
from flowformer.training.finetune import finetune


def main():
    parser = argparse.ArgumentParser(description="Full evaluation pipeline")
    parser.add_argument("--config", default="configs/finetune.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device(args.device)
    data_dir = config["data"]["data_dir"]

    flows = load_labeled_dataset(data_dir, max_packets_per_flow=config["data"]["max_flow_len"])
    print(f"Loaded {len(flows)} flows")

    train_flows, test_flows = per_flow_split(
        flows, train_ratio=config["data"]["train_ratio"]
    )

    results = {}

    # 1. Random Forest baseline
    print("\n" + "=" * 60)
    print("EXAM 1: Random Forest Baseline (per-flow split)")
    print("=" * 60)
    rf_results = run_random_forest(train_flows, test_flows)
    results["random_forest"] = {
        "accuracy": rf_results["accuracy"],
        "f1_macro": rf_results["f1_macro"],
    }

    # 2. FlowFormer frozen encoder
    print("\n" + "=" * 60)
    print("EXAM 2: FlowFormer (frozen encoder, per-flow split)")
    print("=" * 60)
    config_frozen = {**config}
    config_frozen["finetune"] = {**config["finetune"], "frozen_encoder": True}
    config_frozen["output"] = {"dir": "outputs/eval_frozen/"}
    f1_frozen = finetune(flows, config_frozen, device)
    results["flowformer_frozen"] = {"f1_macro": f1_frozen}

    # 3. FlowFormer unfrozen
    print("\n" + "=" * 60)
    print("EXAM 3: FlowFormer (unfrozen, per-flow split)")
    print("=" * 60)
    config_unfrozen = {**config}
    config_unfrozen["finetune"] = {**config["finetune"], "frozen_encoder": False}
    config_unfrozen["output"] = {"dir": "outputs/eval_unfrozen/"}
    f1_unfrozen = finetune(flows, config_unfrozen, device)
    results["flowformer_unfrozen"] = {"f1_macro": f1_unfrozen}

    # Summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"{'Method':<30} {'F1 (macro)':<12}")
    print("-" * 42)
    for method, m in results.items():
        print(f"{method:<30} {m['f1_macro']:.4f}")

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/eval_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to outputs/eval_results.json")


if __name__ == "__main__":
    main()
