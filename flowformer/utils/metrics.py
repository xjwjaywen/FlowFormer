"""Evaluation metrics and analysis utilities."""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score


def compute_embedding_quality(
    embeddings: np.ndarray,
    labels: np.ndarray,
    k: int = 5,
) -> dict:
    """Compute embedding quality metrics following NeurIPS 2025 methodology."""
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.neighbors import NearestNeighbors

    # 1. k-NN class purity
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine")
    nn.fit(embeddings)
    distances, indices = nn.kneighbors(embeddings)

    purity_scores = []
    for i in range(len(embeddings)):
        neighbor_labels = labels[indices[i, 1:]]
        purity = np.mean(neighbor_labels == labels[i])
        purity_scores.append(purity)

    # 2. Anisotropy (average cosine similarity between all pairs)
    n_sample = min(1000, len(embeddings))
    sample_idx = np.random.choice(len(embeddings), n_sample, replace=False)
    sample_emb = embeddings[sample_idx]
    cos_sim = cosine_similarity(sample_emb)
    np.fill_diagonal(cos_sim, 0)
    anisotropy = cos_sim.sum() / (n_sample * (n_sample - 1))

    return {
        "knn_purity": np.mean(purity_scores),
        "anisotropy": anisotropy,
    }


def frozen_encoder_eval(
    model,
    test_loader,
    device: torch.device,
) -> dict:
    """Run frozen-encoder evaluation (the SIGCOMM 2025 gold standard)."""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            result = model(batch)
            preds = result["logits"].argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch["label"].cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    return {
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "f1_weighted": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
    }
