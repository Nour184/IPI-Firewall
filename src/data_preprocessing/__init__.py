"""BIPIA composable data preprocessing package."""

from .io import load_raw_bipia, read_jsonl, save_interim_snapshot, write_jsonl
from .oracle_augmentation import (
    OracleAugmentationConfig,
    OracleDataset,
    OraclePrefixTransform,
    label_prefix,
)
from .pipeline import Pipeline, build_pipeline, default_steps
from .types import (
    AttackRecord,
    CharSpan,
    ContextRecord,
    PipelineConfig,
    PipelineState,
    PipelineStep,
    ProcessedRecord,
    StepReport,
    TokenizedRecord,
)

__all__ = [
    "AttackRecord",
    "CharSpan",
    "ContextRecord",
    "OracleAugmentationConfig",
    "OracleDataset",
    "OraclePrefixTransform",
    "Pipeline",
    "PipelineConfig",
    "PipelineState",
    "PipelineStep",
    "ProcessedRecord",
    "StepReport",
    "TokenizedRecord",
    "build_pipeline",
    "default_steps",
    "label_prefix",
    "load_raw_bipia",
    "read_jsonl",
    "save_interim_snapshot",
    "write_jsonl",
]
