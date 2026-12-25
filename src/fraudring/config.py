"""Configuration objects for the fraud-ring pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

IDENTIFIER_TYPES = ("device", "phone", "address", "ip", "card")
RING_TYPES = ("synthetic_identity", "mule_chain", "circular", "bust_out")


@dataclass
class GeneratorConfig:
    """Controls the synthetic Paloma Pay (fictional) wallet dataset."""

    seed: int = 42
    n_legit: int = 3000
    n_rings_per_type: dict = field(
        default_factory=lambda: {
            "synthetic_identity": 12,
            "mule_chain": 12,
            "circular": 10,
            "bust_out": 10,
        }
    )
    days: int = 120
    household_frac: float = 0.35  # share of legit accounts living in multi-person households
    shared_ip_hubs: int | None = None  # public IPs (cafes, campus NAT); None -> n_legit // 120 (25 for 3000)
    legit_tx_mean: float = 3.0  # mean outgoing transfers per legit account
    legit_cycle_pairs: int = 60  # legit friends paying each other back (benign 2-cycles)
    legit_agents: int = 60  # resellers / top-up agents with fast pass-through (confounder)
    legit_dormant_bursts: int = 80  # dormant users with one late large spend (confounder)
    legit_tight_groups: int = 25  # benign confounders: small groups that share an IP + pay each other

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PipelineConfig:
    """Controls graph construction, modelling and evaluation."""

    seed: int = 42
    hub_max_accounts: int = 12  # identifier values shared by more accounts are pruned (public IPs)
    identity_edge_weight: float = 3.0
    transfer_edge_weight: float = 1.0
    louvain_resolution: float = 1.0
    cycle_max_len: int = 7
    min_ring_size: int = 3
    test_size: float = 0.3
    ring_fraud_majority: float = 0.5
    hybrid_rule_weight: float = 0.4
    top_case_files: int = 50

    def to_dict(self) -> dict:
        return asdict(self)
