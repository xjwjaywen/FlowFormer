#!/bin/bash
# MVP experiment: full pipeline on ISCX-VPN
# Usage: bash scripts/run_mvp.sh

set -e

echo "============================================"
echo "FlowFormer MVP Experiment"
echo "============================================"

# Step 0: Check data
if [ ! -d "data/iscx-vpn" ]; then
    echo "ERROR: data/iscx-vpn/ not found."
    echo ""
    echo "Please download ISCX-VPN-NonVPN-2016 dataset and organize as:"
    echo "  data/iscx-vpn/"
    echo "    ├── chat/"
    echo "    │   ├── aim_chat1.pcap"
    echo "    │   └── ..."
    echo "    ├── email/"
    echo "    ├── file_transfer/"
    echo "    ├── streaming/"
    echo "    ├── voip/"
    echo "    ├── vpn_chat/"
    echo "    ├── vpn_email/"
    echo "    └── ..."
    echo ""
    echo "Download from: https://www.unb.ca/cic/datasets/vpn.html"
    exit 1
fi

# Step 1: Run Random Forest baseline
echo ""
echo ">>> Step 1: Random Forest baseline"
python run_baseline.py --config configs/finetune.yaml --method rf

# Step 2: Pre-training (skip if checkpoint exists)
if [ ! -f "outputs/pretrain/checkpoints/best.pt" ]; then
    if [ -d "data/pretrain" ] && [ "$(find data/pretrain -name '*.pcap*' | head -1)" ]; then
        echo ""
        echo ">>> Step 2: Pre-training"
        python run_pretrain.py --config configs/pretrain.yaml
    else
        echo ""
        echo ">>> Step 2: Skipping pre-training (no data in data/pretrain/)"
        echo "    To run pre-training, place unlabeled pcap files in data/pretrain/"
        echo "    Proceeding with random initialization..."
    fi
else
    echo ""
    echo ">>> Step 2: Pre-trained checkpoint found, skipping"
fi

# Step 3: Fine-tune + frozen encoder evaluation
echo ""
echo ">>> Step 3: Full evaluation (frozen + unfrozen + RF)"
python run_eval.py --config configs/finetune.yaml

echo ""
echo "============================================"
echo "MVP experiment complete!"
echo "Results: outputs/eval_results.json"
echo "============================================"
