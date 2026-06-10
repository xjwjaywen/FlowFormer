"""Random Forest baseline using handcrafted flow-level features."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

from ..data.pcap_parser import Flow


def extract_flow_features(flow: Flow) -> np.ndarray:
    """Extract handcrafted statistical features from a flow."""
    packets = flow.packets
    directions = flow.directions
    timestamps = flow.timestamps
    n = len(packets)

    pkt_sizes = np.array([len(p) for p in packets], dtype=np.float64)
    iats = np.diff(timestamps) if n > 1 else np.array([0.0])

    fwd_mask = np.array(directions) == 0
    bwd_mask = ~fwd_mask
    fwd_sizes = pkt_sizes[fwd_mask] if fwd_mask.any() else np.array([0.0])
    bwd_sizes = pkt_sizes[bwd_mask] if bwd_mask.any() else np.array([0.0])

    def stats(arr):
        if len(arr) == 0:
            return [0, 0, 0, 0, 0]
        return [
            np.mean(arr),
            np.std(arr),
            np.min(arr),
            np.max(arr),
            np.median(arr),
        ]

    features = []

    # Flow-level stats
    features.append(n)
    features.append(timestamps[-1] - timestamps[0] if n > 1 else 0)  # duration
    features.append(np.sum(pkt_sizes))  # total bytes

    # Packet size stats (all, fwd, bwd)
    features.extend(stats(pkt_sizes))
    features.extend(stats(fwd_sizes))
    features.extend(stats(bwd_sizes))

    # IAT stats
    features.extend(stats(iats))

    # Direction stats
    features.append(fwd_mask.sum())
    features.append(bwd_mask.sum())
    features.append(fwd_mask.sum() / max(n, 1))

    # Byte ratios
    features.append(np.sum(fwd_sizes) / max(np.sum(pkt_sizes), 1))

    # Burst features
    bursts = []
    current_dir = directions[0] if n > 0 else -1
    current_burst = 1
    for i in range(1, n):
        if directions[i] == current_dir:
            current_burst += 1
        else:
            bursts.append(current_burst)
            current_dir = directions[i]
            current_burst = 1
    bursts.append(current_burst)
    features.extend(stats(bursts))

    # Percentiles of packet sizes
    for p in [10, 25, 75, 90]:
        features.append(np.percentile(pkt_sizes, p))

    return np.array(features, dtype=np.float64)


def run_random_forest(
    train_flows: list[Flow],
    test_flows: list[Flow],
    n_estimators: int = 200,
    random_state: int = 42,
) -> dict:
    labels = sorted(set(f.label for f in train_flows if f.label))
    label_map = {l: i for i, l in enumerate(labels)}

    print(f"Extracting features for {len(train_flows)} train flows...")
    X_train = np.array([extract_flow_features(f) for f in train_flows])
    y_train = np.array([label_map[f.label] for f in train_flows])

    print(f"Extracting features for {len(test_flows)} test flows...")
    X_test = np.array([extract_flow_features(f) for f in test_flows])
    y_test = np.array([
        label_map.get(f.label, -1) for f in test_flows
    ])

    valid_mask = y_test >= 0
    X_test = X_test[valid_mask]
    y_test = y_test[valid_mask]

    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"Training Random Forest (n_estimators={n_estimators})...")
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        n_jobs=-1,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n=== Random Forest Results ===")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"F1 (macro):  {f1_macro:.4f}")
    print(f"F1 (weight): {f1_weighted:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=labels, zero_division=0)}")

    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "model": clf,
        "label_map": label_map,
    }
