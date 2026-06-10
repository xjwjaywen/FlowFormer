"""
PCAP parser: reads pcap files, groups packets into flows,
applies per-flow splitting, and filters leaky fields.
"""

import hashlib
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from scapy.layers.inet import IP, TCP, UDP
from scapy.packet import Packet
from scapy.utils import PcapReader


@dataclass
class Flow:
    flow_id: str
    packets: list[Packet]
    directions: list[int]
    timestamps: list[float]
    label: Optional[str] = None

    @property
    def five_tuple(self) -> str:
        return self.flow_id


def compute_flow_id(pkt: Packet) -> tuple[str, int]:
    if not pkt.haslayer(IP):
        return None, -1

    ip = pkt[IP]
    proto = ip.proto
    src, dst = ip.src, ip.dst

    if pkt.haslayer(TCP):
        sport = pkt[TCP].sport
        dport = pkt[TCP].dport
    elif pkt.haslayer(UDP):
        sport = pkt[UDP].sport
        dport = pkt[UDP].dport
    else:
        sport, dport = 0, 0

    if (src, sport) <= (dst, dport):
        fwd = f"{src}:{sport}-{dst}:{dport}-{proto}"
        direction = 0
    else:
        fwd = f"{dst}:{dport}-{src}:{sport}-{proto}"
        direction = 1

    return fwd, direction


def parse_pcap(pcap_path: str, max_packets_per_flow: int = 50) -> list[Flow]:
    flow_map: dict[str, dict] = defaultdict(
        lambda: {"packets": [], "directions": [], "timestamps": []}
    )

    with PcapReader(str(pcap_path)) as reader:
        for pkt in reader:
            if not pkt.haslayer(IP):
                continue

            flow_id, direction = compute_flow_id(pkt)
            if flow_id is None:
                continue

            entry = flow_map[flow_id]
            if len(entry["packets"]) >= max_packets_per_flow:
                continue

            entry["packets"].append(pkt)
            entry["directions"].append(direction)
            entry["timestamps"].append(float(pkt.time))

    flows = []
    for flow_id, data in flow_map.items():
        if len(data["packets"]) < 3:
            continue
        flows.append(
            Flow(
                flow_id=flow_id,
                packets=data["packets"],
                directions=data["directions"],
                timestamps=data["timestamps"],
            )
        )

    return flows


def per_flow_split(
    flows: list[Flow],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[list[Flow], list[Flow]]:
    """Split flows ensuring no flow appears in both train and test."""
    import random

    rng = random.Random(seed)
    shuffled = list(flows)
    rng.shuffle(shuffled)

    split_idx = int(len(shuffled) * train_ratio)
    return shuffled[:split_idx], shuffled[split_idx:]


def per_flow_split_by_ip(
    flows: list[Flow],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[list[Flow], list[Flow]]:
    """Stricter split: all flows sharing any IP go to the same set."""
    import random
    from collections import defaultdict

    rng = random.Random(seed)

    ip_to_flows: dict[str, list[int]] = defaultdict(list)
    for i, flow in enumerate(flows):
        parts = flow.flow_id.split("-")
        src_ip = parts[0].rsplit(":", 1)[0]
        dst_ip = parts[1].rsplit(":", 1)[0]
        ip_to_flows[src_ip].append(i)
        ip_to_flows[dst_ip].append(i)

    uf = list(range(len(flows)))

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            uf[ra] = rb

    for indices in ip_to_flows.values():
        for j in range(1, len(indices)):
            union(indices[0], indices[j])

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(flows)):
        groups[find(i)].append(i)

    group_list = list(groups.values())
    rng.shuffle(group_list)

    train_indices, test_indices = [], []
    total = len(flows)
    current = 0
    for group in group_list:
        if current / total < train_ratio:
            train_indices.extend(group)
        else:
            test_indices.extend(group)
        current += len(group)

    return (
        [flows[i] for i in train_indices],
        [flows[i] for i in test_indices],
    )


def load_labeled_dataset(
    data_dir: str,
    max_packets_per_flow: int = 50,
) -> list[Flow]:
    """Load labeled dataset where each subdirectory is a class."""
    data_path = Path(data_dir)
    all_flows = []

    for label_dir in sorted(data_path.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name

        for pcap_file in label_dir.glob("*.pcap*"):
            flows = parse_pcap(str(pcap_file), max_packets_per_flow)
            for flow in flows:
                flow.label = label
            all_flows.extend(flows)

    return all_flows
