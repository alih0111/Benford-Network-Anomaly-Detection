"""Fixed data contract and experimental configuration from the final thesis."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np


# Fifteen fields reported as the common CICIDS2017/CSE-CIC-IDS2018 profile.
# Keys are the canonical names used inside the project; values cover the two
# datasets' long and shortened headers.
FLOW_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "Flow Duration": ("Flow Duration",),
    "Total Fwd Packets": ("Total Fwd Packets", "Tot Fwd Pkts"),
    "Total Backward Packets": ("Total Backward Packets", "Tot Bwd Pkts"),
    "Total Length of Fwd Packets": (
        "Total Length of Fwd Packets",
        "TotLen Fwd Pkts",
    ),
    "Total Length of Bwd Packets": (
        "Total Length of Bwd Packets",
        "TotLen Bwd Pkts",
    ),
    "Fwd Packet Length Mean": ("Fwd Packet Length Mean", "Fwd Pkt Len Mean"),
    "Bwd Packet Length Mean": ("Bwd Packet Length Mean", "Bwd Pkt Len Mean"),
    "Flow Bytes/s": ("Flow Bytes/s", "Flow Byts/s"),
    "Flow Packets/s": ("Flow Packets/s", "Flow Pkts/s"),
    "Flow IAT Mean": ("Flow IAT Mean",),
    "Flow IAT Std": ("Flow IAT Std",),
    "Fwd IAT Mean": ("Fwd IAT Mean",),
    "Bwd IAT Mean": ("Bwd IAT Mean",),
    "Packet Length Mean": ("Packet Length Mean", "Pkt Len Mean"),
    "Packet Length Std": ("Packet Length Std", "Pkt Len Std"),
}

FLOW_FIELDS: tuple[str, ...] = tuple(FLOW_FIELD_ALIASES)
SUMMARY_STATISTICS: tuple[str, ...] = ("mean", "std", "median", "min", "max", "p90")
BENFORD_DIGITS = np.arange(10, 100, dtype=int)
BENFORD_THEORETICAL = np.log10(1.0 + 1.0 / BENFORD_DIGITS)


@dataclass(frozen=True)
class FlowExperimentConfig:
    """Configuration matching the reported flow-level protocol by default."""

    window_size: int = 500
    partial_window_fraction: float = 0.20
    attack_share_threshold: float = 0.05
    n_splits: int = 5
    inner_splits: int = 3
    random_seed: int = 42
    chunksize: int = 100_000
    max_iter: int = 2_000
    bootstrap_repetitions: int = 2_000

    @property
    def minimum_partial_window(self) -> int:
        return max(1, ceil(self.window_size * self.partial_window_fraction))


def default_cicids2017_dir(project_root: Path) -> Path:
    """Find the organized CICIDS2017 folder when run from this workspace."""

    for parent in (project_root, *project_root.parents):
        candidate = (
            parent
            / "04_داده‌ها"
            / "01_مجموعه‌داده‌های_مرجع"
            / "CICIDS 2017"
            / "MachineLearningCVE"
        )
        if candidate.exists():
            return candidate
    return project_root / "data" / "CICIDS2017"
