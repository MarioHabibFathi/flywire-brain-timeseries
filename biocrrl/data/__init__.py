"""Tier 1D benchmark data loaders and chaotic dynamical-system generators."""

from biocrrl.data.chaos import (
    ChaosProtocolADataset,
    ChaosProtocolBDataset,
    generate_lorenz63,
    generate_lorenz96,
    generate_mackey_glass,
)
from biocrrl.data.monash import (
    MONASH_OFFICIAL_SPECS,
    MonashForecastDataset,
    MonashSeriesRecord,
    parse_monash_tsf,
)
from biocrrl.data.ucr_uea import (
    ClassificationDataset,
    UCRSummaryEntry,
    discover_local_ucr_datasets,
    load_ucr_dataset_by_name,
    load_ucr_datasummary,
    load_ucr_tsv_split,
    load_uea_ts_split,
    parse_uea_ts_file,
    validate_ucr_file_integrity,
)

__all__ = [
    "MONASH_OFFICIAL_SPECS",
    "ChaosProtocolADataset",
    "ChaosProtocolBDataset",
    "ClassificationDataset",
    "MonashForecastDataset",
    "MonashSeriesRecord",
    "UCRSummaryEntry",
    "discover_local_ucr_datasets",
    "generate_lorenz63",
    "generate_lorenz96",
    "generate_mackey_glass",
    "load_ucr_dataset_by_name",
    "load_ucr_datasummary",
    "load_ucr_tsv_split",
    "load_uea_ts_split",
    "parse_monash_tsf",
    "parse_uea_ts_file",
    "validate_ucr_file_integrity",
]
