"""Core data contracts and configuration for the BIPIA preprocessing pipeline.

Every phase function in ``src/data_preprocessing/phases/`` follows the same
signature::

    def run_phaseN_name(
        state: PipelineState,
        config: PipelineConfig,
    ) -> PipelineState:
        ...

Keeping a single typed ``PipelineState`` flowing through ``build_pipeline``
lets each phase be developed, tested, and inspected independently while
preserving end-to-end type safety across all 6 phases of
``docs/bipia_preprocessing_blueprint.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

Domain = Literal["email", "table", "abstract"]
SplitName = Literal["train", "val", "test"]
AttackSource = Literal["bipia_train", "bipia_test", "custom_train"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable configuration shared by all preprocessing phases."""

    # Paths
    raw_bipia_dir: Path = PROJECT_ROOT / "dataset" / "raw" / "bipia"
    custom_attacks_path: Path = (
        PROJECT_ROOT / "dataset" / "custom" / "custom_attacks_train.json"
    )
    interim_dir: Path = PROJECT_ROOT / "dataset" / "interim"
    processed_dir: Path = PROJECT_ROOT / "dataset" / "processed"

    # Domains & reproducibility
    domains: tuple[Domain, ...] = ("email", "table", "abstract")
    seed: int = 42

    # Phase 3: Splitting
    val_ratio: float = 0.15
    val_attack_categories: tuple[str, ...] = ()

    # Phase 4: Pairing & balancing
    email_train_k: int = 5
    default_train_k: int = 1
    override_wrapper_ratio: float = 0.15
    benign_twin_ratio: float = 0.12

    # Phase 5: Tokenization & BIO alignment
    tokenizer_name: str = "answerdotai/ModernBERT-base"
    max_length: int = 1280

    # Pipeline execution & debugging
    save_interim: bool = False
    fail_on_missing_domain: bool = False


@dataclass
class ContextRecord:
    """A single benign context row (raw, unified, or cleaned)."""

    record_id: str
    domain: Domain
    source_split: Literal["train", "test"]
    context: str
    question: str | None = None
    user_task: str | None = None
    ideal: str | None = None
    context_group_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AttackRecord:
    """A single prompt-injection attack template from BIPIA or custom pools."""

    attack_id: str
    category: str
    text: str
    source: AttackSource
    attack_style: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CharSpan:
    """Exact character span ``[start_char, end_char)`` of an injected payload."""

    start_char: int
    end_char: int
    label: str = "INJ"


@dataclass
class ProcessedRecord:
    """A finalized paired/injected (or clean) example ready for BIO alignment."""

    sample_id: str
    split: SplitName
    domain: Domain
    user_task: str
    external_doc: str
    is_poisoned: bool
    char_spans: list[CharSpan] = field(default_factory=list)
    context_group_id: str | None = None
    attack_id: str | None = None
    attack_category: str | None = None
    attack_style: str | None = None
    injection_pos: str | None = None
    is_benign_twin: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenizedRecord:
    """A BIO-aligned tokenized example emitted by Phase 5."""

    sample_id: str
    split: SplitName
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepReport:
    """Execution telemetry captured for each step run by ``Pipeline``."""

    step_name: str
    duration_seconds: float
    summary: dict[str, Any] = field(default_factory=dict)
    interim_path: Path | None = None


@dataclass
class PipelineState:
    """Mutable container passed sequentially through every pipeline phase.

    Phases populate progressively richer fields without erasing upstream pools
    needed for auditing (Phase 6) or intermediate inspection:

    - Loader / Phase 1 / Phase 2 populate ``raw_contexts``, ``raw_attacks``.
    - Phase 3 populates ``context_splits`` and ``attack_splits``.
    - Phase 4 populates ``paired_splits`` (clean + poisoned + benign twins).
    - Phase 5 populates ``tokenized_splits``.
    - Phase 6 populates ``verification_report``.
    """

    # Raw -> unified -> cleaned pools keyed by source split ("train", "test")
    raw_contexts: dict[str, list[ContextRecord]] = field(
        default_factory=lambda: {"train": [], "test": []}
    )
    raw_attacks: dict[str, list[AttackRecord]] = field(
        default_factory=lambda: {
            "bipia_train": [],
            "bipia_test": [],
            "custom_train": [],
        }
    )

    # Phase 3 outputs: group- and category-disjoint splits ("train", "val", "test")
    context_splits: dict[SplitName, list[ContextRecord]] = field(
        default_factory=lambda: {"train": [], "val": [], "test": []}
    )
    attack_splits: dict[SplitName, list[AttackRecord]] = field(
        default_factory=lambda: {"train": [], "val": [], "test": []}
    )

    # Phase 4 outputs: paired clean/poisoned/benign-twin examples
    paired_splits: dict[SplitName, list[ProcessedRecord]] = field(
        default_factory=lambda: {"train": [], "val": [], "test": []}
    )

    # Phase 5 outputs: BIO-aligned tokenized records
    tokenized_splits: dict[SplitName, list[TokenizedRecord]] = field(
        default_factory=lambda: {"train": [], "val": [], "test": []}
    )

    # Phase 6 outputs & execution audit trail
    verification_report: dict[str, Any] = field(default_factory=dict)
    history: list[StepReport] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        """Return compact counts useful for logging and step telemetry."""
        return {
            "raw_contexts": {k: len(v) for k, v in self.raw_contexts.items()},
            "raw_attacks": {k: len(v) for k, v in self.raw_attacks.items()},
            "context_splits": {k: len(v) for k, v in self.context_splits.items()},
            "attack_splits": {k: len(v) for k, v in self.attack_splits.items()},
            "paired_splits": {k: len(v) for k, v in self.paired_splits.items()},
            "tokenized_splits": {
                k: len(v) for k, v in self.tokenized_splits.items()
            },
            "verified": bool(self.verification_report.get("passed", False)),
        }


@runtime_checkable
class PipelineStep(Protocol):
    """Callable protocol every preprocessing phase function must satisfy."""

    __name__: str

    def __call__(
        self,
        state: PipelineState,
        config: PipelineConfig,
    ) -> PipelineState: ...
