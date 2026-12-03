"""BIPIA composable data preprocessing package."""

from .io import load_raw_bipia, read_jsonl, save_interim_snapshot, write_jsonl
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
    "Pipeline",
    "PipelineConfig",
    "PipelineState",
    "PipelineStep",
    "ProcessedRecord",
    "StepReport",
    "TokenizedRecord",
    "build_pipeline",
    "default_steps",
    "load_raw_bipia",
    "read_jsonl",
    "save_interim_snapshot",
    "write_jsonl",
]
