"""Phase modules implementing the 6-phase BIPIA preprocessing blueprint.

Each phase lives in its own file so team members can develop and merge each
phase on an independent branch off ``data-pipeline`` without merge conflicts.
"""

from .phase1_schema import clean_email_task, run_phase1_schema
from .phase2_cleaning import run_phase2_cleaning
from .phase3_splitting import run_phase3_splitting
from .phase4_pairing import augment_email_task, run_phase4_pairing
from .phase5_tokenization import run_phase5_tokenization
from .phase6_verify import run_phase6_verify

__all__ = [
    "augment_email_task",
    "clean_email_task",
    "run_phase1_schema",
    "run_phase2_cleaning",
    "run_phase3_splitting",
    "run_phase4_pairing",
    "run_phase5_tokenization",
    "run_phase6_verify",
]
