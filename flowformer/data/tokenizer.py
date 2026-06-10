"""
Protocol-aware tokenizer for encrypted traffic.
Each protocol field maps to exactly one token, preserving semantic boundaries.
Leaky fields (SeqNo, AckNo, etc.) are excluded by design.
"""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.tls.handshake import TLSClientHello
from scapy.layers.tls.record import TLS
from scapy.packet import Packet, Raw


class FieldType(IntEnum):
    PAD = 0
    FLOW_CLS = 1
    PKT_SEP = 2

    IP_VERSION = 10
    IP_IHL = 11
    IP_TOS = 12
    IP_TOTAL_LEN = 13
    IP_FLAGS = 14
    IP_FRAG_OFFSET = 15
    IP_TTL = 16
    IP_PROTO = 17

    TCP_DST_PORT = 20
    TCP_DATA_OFFSET = 21
    TCP_FLAGS = 22
    TCP_WINDOW = 23
    TCP_URG_PTR = 24
    TCP_OPTIONS_KIND = 25

    UDP_DST_PORT = 30
    UDP_LEN = 31

    TLS_CONTENT_TYPE = 40
    TLS_VERSION = 41
    TLS_LENGTH = 42

    PKT_SIZE = 50
    PKT_DIRECTION = 51
    PKT_IAT = 52
    PAYLOAD_LEN = 53

    JA4_META = 60
    JA4_CIPHER = 61
    JA4_EXT = 62


LEAKY_FIELDS = {
    "IP_id", "IP_chksum", "IP_src", "IP_dst",
    "TCP_sport", "TCP_seq", "TCP_ack", "TCP_chksum",
    "TCP_options_timestamp",
    "UDP_sport", "UDP_chksum",
}

CONTINUOUS_FIELDS = {
    FieldType.IP_TOTAL_LEN, FieldType.IP_TTL, FieldType.TCP_WINDOW,
    FieldType.UDP_LEN, FieldType.TLS_LENGTH, FieldType.PKT_SIZE,
    FieldType.PKT_IAT, FieldType.PAYLOAD_LEN,
}

CATEGORICAL_FIELD_VOCAB = {
    FieldType.IP_VERSION: 16,
    FieldType.IP_IHL: 16,
    FieldType.IP_TOS: 256,
    FieldType.IP_FLAGS: 8,
    FieldType.IP_FRAG_OFFSET: 8192,
    FieldType.IP_PROTO: 256,
    FieldType.TCP_DST_PORT: 65536,
    FieldType.TCP_DATA_OFFSET: 16,
    FieldType.TCP_FLAGS: 256,
    FieldType.TCP_URG_PTR: 256,
    FieldType.TCP_OPTIONS_KIND: 64,
    FieldType.UDP_DST_PORT: 65536,
    FieldType.TLS_CONTENT_TYPE: 256,
    FieldType.TLS_VERSION: 16,
    FieldType.PKT_DIRECTION: 2,
}


@dataclass
class TokenizedPacket:
    field_types: list[int]
    field_values: list[float]
    is_continuous: list[bool]


@dataclass
class TokenizedFlow:
    field_types: np.ndarray     # (num_packets, max_fields) int
    field_values: np.ndarray    # (num_packets, max_fields) float
    is_continuous: np.ndarray   # (num_packets, max_fields) bool
    attention_mask: np.ndarray  # (num_packets, max_fields) bool
    packet_mask: np.ndarray     # (num_packets,) bool
    num_packets: int


class ProtocolAwareTokenizer:

    def __init__(self, max_packets: int = 20, max_fields: int = 32):
        self.max_packets = max_packets
        self.max_fields = max_fields

    def tokenize_packet(
        self, pkt: Packet, direction: int, iat: float
    ) -> TokenizedPacket:
        field_types = []
        field_values = []
        is_continuous = []

        def add(ft: FieldType, val: float):
            field_types.append(int(ft))
            field_values.append(float(val))
            is_continuous.append(ft in CONTINUOUS_FIELDS)

        add(FieldType.PKT_DIRECTION, direction)
        add(FieldType.PKT_IAT, np.log1p(iat * 1000))
        add(FieldType.PKT_SIZE, np.log1p(len(pkt)))

        if pkt.haslayer(IP):
            ip = pkt[IP]
            add(FieldType.IP_VERSION, ip.version)
            add(FieldType.IP_IHL, ip.ihl)
            add(FieldType.IP_TOS, ip.tos)
            add(FieldType.IP_TOTAL_LEN, np.log1p(ip.len))
            add(FieldType.IP_FLAGS, int(ip.flags))
            add(FieldType.IP_FRAG_OFFSET, ip.frag)
            add(FieldType.IP_TTL, ip.ttl)
            add(FieldType.IP_PROTO, ip.proto)

        if pkt.haslayer(TCP):
            tcp = pkt[TCP]
            add(FieldType.TCP_DST_PORT, tcp.dport)
            add(FieldType.TCP_DATA_OFFSET, tcp.dataofs or 0)
            add(FieldType.TCP_FLAGS, int(tcp.flags))
            add(FieldType.TCP_WINDOW, np.log1p(tcp.window))
            add(FieldType.TCP_URG_PTR, tcp.urgptr)

        elif pkt.haslayer(UDP):
            udp = pkt[UDP]
            add(FieldType.UDP_DST_PORT, udp.dport)
            add(FieldType.UDP_LEN, np.log1p(udp.len))

        if pkt.haslayer(TLS):
            tls = pkt[TLS]
            add(FieldType.TLS_CONTENT_TYPE, getattr(tls, "type", 0))
            version = getattr(tls, "version", 0)
            tls_ver_map = {0x0301: 1, 0x0302: 2, 0x0303: 3, 0x0304: 4}
            add(FieldType.TLS_VERSION, tls_ver_map.get(version, 0))
            add(FieldType.TLS_LENGTH, np.log1p(getattr(tls, "len", 0)))

        payload_len = len(pkt[Raw].load) if pkt.haslayer(Raw) else 0
        add(FieldType.PAYLOAD_LEN, np.log1p(payload_len))

        return TokenizedPacket(field_types, field_values, is_continuous)

    def tokenize_flow(
        self,
        packets: list[Packet],
        directions: list[int],
        timestamps: list[float],
    ) -> TokenizedFlow:
        n = min(len(packets), self.max_packets)

        field_types = np.zeros((self.max_packets, self.max_fields), dtype=np.int64)
        field_values = np.zeros((self.max_packets, self.max_fields), dtype=np.float32)
        is_continuous = np.zeros(
            (self.max_packets, self.max_fields), dtype=np.bool_
        )
        attention_mask = np.zeros(
            (self.max_packets, self.max_fields), dtype=np.bool_
        )
        packet_mask = np.zeros(self.max_packets, dtype=np.bool_)

        for i in range(n):
            iat = 0.0 if i == 0 else timestamps[i] - timestamps[i - 1]
            tok = self.tokenize_packet(packets[i], directions[i], iat)

            m = min(len(tok.field_types), self.max_fields)
            field_types[i, :m] = tok.field_types[:m]
            field_values[i, :m] = tok.field_values[:m]
            is_continuous[i, :m] = tok.is_continuous[:m]
            attention_mask[i, :m] = True
            packet_mask[i] = True

        return TokenizedFlow(
            field_types=field_types,
            field_values=field_values,
            is_continuous=is_continuous,
            attention_mask=attention_mask,
            packet_mask=packet_mask,
            num_packets=n,
        )
