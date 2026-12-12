"""Central configuration: paths, seeds and dataset specifications."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SPLITS = ROOT / "data" / "splits"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SEED = 42
TEST_FRACTION = 0.20
CV_FOLDS = 5


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    url: str
    raw_file: str
    licence: str
    citation: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    binary: tuple[str, ...]
    treatment_col: str
    # raw treatment value -> arm index (0 = control)
    arm_map: dict
    arm_names: tuple[str, ...]  # index -> display name
    outcomes: tuple[str, ...]
    primary_outcome: str
    # columns that must NEVER be used as features (outcomes, post-treatment, redundant copies)
    excluded: tuple[str, ...] = field(default_factory=tuple)

    @property
    def features(self) -> tuple[str, ...]:
        return self.numeric + self.categorical + self.binary

    @property
    def n_arms(self) -> int:
        return len(self.arm_names)


HILLSTROM = DatasetSpec(
    name="hillstrom",
    url="http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    raw_file="hillstrom.csv",
    licence="No licence stated by the publisher (Kevin Hillstrom, MineThatData, 2008). Used with attribution for research/education.",
    citation="Hillstrom, K. (2008). The MineThatData E-Mail Analytics And Data Mining Challenge.",
    numeric=("recency", "history"),
    categorical=("zip_code", "channel"),
    binary=("mens", "womens", "newbie"),
    treatment_col="segment",
    arm_map={"No E-Mail": 0, "Mens E-Mail": 1, "Womens E-Mail": 2},
    arm_names=("No email", "Men's email", "Women's email"),
    outcomes=("visit", "conversion", "spend"),
    primary_outcome="visit",
    excluded=("visit", "conversion", "spend", "history_segment", "segment"),
)

CRITEO = DatasetSpec(
    name="criteo",
    url="https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz",
    raw_file="criteo_sample15.parquet",
    licence="CC BY-NC-SA 4.0 (Criteo AI Lab). Non-commercial use.",
    citation="Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R. (2018). A Large Scale Benchmark for Uplift Modeling. AdKDD 2018.",
    numeric=tuple(f"f{i}" for i in range(12)),
    categorical=(),
    binary=(),
    treatment_col="treatment",
    arm_map={0: 0, 1: 1},
    arm_names=("No ad", "Ad shown"),
    outcomes=("visit", "conversion"),
    primary_outcome="visit",
    # exposure is post-treatment (whether the ad was actually shown) -> leakage
    excluded=("visit", "conversion", "exposure", "treatment"),
)

CRITEO_SAMPLE_FRACTION = 0.15

SPECS = {s.name: s for s in (HILLSTROM, CRITEO)}
