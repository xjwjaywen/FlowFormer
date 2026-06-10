# FlowFormer

Evaluation-robust foundation model for encrypted traffic classification.

Addresses the evaluation crisis identified by SIGCOMM 2025 ("The Sweet Danger of Sugar"): existing traffic foundation models achieve near-random performance under proper per-flow splitting with frozen encoders, while Random Forest reaches 82.4% F1.

## Architecture

- **Protocol-aware tokenizer**: each protocol field → one token, leaky fields (SeqNo, AckNo, IP, etc.) excluded by design
- **Dual-axis Transformer**: intra-packet attention (field correlations) + inter-packet attention (temporal patterns)
- **Pre-training**: Masked Field Prediction (MFP) + Burst Contrastive Discrimination (BCD)

## Quick Start

```bash
pip install -r requirements.txt

# 1. Prepare data
#    Place labeled pcap files in data/iscx-vpn/{class_name}/*.pcap
#    Place unlabeled pcap files in data/pretrain/*.pcap (optional)

# 2. Run MVP experiment
bash scripts/run_mvp.sh

# Or run steps individually:
python run_baseline.py                          # Random Forest baseline
python run_pretrain.py                          # Pre-train
python run_finetune.py                          # Fine-tune (unfrozen)
python run_finetune.py --frozen                 # Fine-tune (frozen encoder)
python run_eval.py                              # Full evaluation
```

## Evaluation Protocol

Following SIGCOMM 2025 methodology:
1. **Per-flow split**: all packets from one flow in train OR test, never both
2. **Frozen encoder**: pre-trained weights frozen, only MLP classifier trained
3. **Leakage ablation**: verify performance doesn't depend on removed fields

## Project Structure

```
flowformer/
├── data/
│   ├── tokenizer.py          # Protocol-aware tokenizer
│   ├── pcap_parser.py        # PCAP → Flow extraction
│   └── dataset.py            # PyTorch datasets
├── models/
│   ├── embedding.py          # Multi-modal field embeddings
│   └── flowformer.py         # Dual-axis Transformer
├── training/
│   ├── pretrain.py           # Pre-training loop
│   └── finetune.py           # Fine-tuning + evaluation
├── baselines/
│   └── random_forest.py      # RF baseline with flow features
└── utils/
    └── metrics.py            # Embedding quality analysis
```
