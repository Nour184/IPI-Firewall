# BIPIA Preprocessing Pipeline — Contributor Pattern Guide

This guide defines the standard pattern for implementing each phase of [bipia_preprocessing_blueprint.md](bipia_preprocessing_blueprint.md) on top of the `data-pipeline` branch.

## Architecture Overview

```text
src/data_preprocessing/
├── __init__.py          # Public exports (build_pipeline, Pipeline, PipelineConfig, PipelineState, ...)
├── types.py             # Shared dataclasses & PipelineStep protocol
├── io.py                # Raw BIPIA loader, JSONL helpers, and optional interim snapshots
├── pipeline.py          # build_pipeline() factory and inspectable Pipeline runner
├── text_cleaner.py      # Pure helper for Phase 1, Problem 2 (clean_email_task — keep as-is)
└── phases/
    ├── __init__.py      # Exports run_phase1_schema .. run_phase6_verify
    ├── phase1_schema.py # Phase 1: Schema unification & Segment A
    ├── phase2_cleaning.py # Phase 2: Minimal text normalization
    ├── phase3_splitting.py # Phase 3: Leakage removal & group/category splits
    ├── phase4_pairing.py # Phase 4: Controlled pairing, injections, benign twins & frozen test
    ├── phase5_tokenization.py # Phase 5: ModernBERT tokenization & BIO alignment
    └── phase6_verify.py # Phase 6: Mandatory post-build verification gate
```

## The Two-Layer Function Pattern

1. **Macro Phase Entrypoint (`PipelineStep`)**: Every phase file exposes one top-level function with the signature:

   ```python
   def run_phaseN_name(
       state: PipelineState,
       config: PipelineConfig,
   ) -> PipelineState:
       ...
       return state
   ```

   - Read upstream data from `state`, populate your phase's fields on `state`, and return `state`.
   - Use `random.Random(config.seed)` (or a deterministic sub-seed derived from `config.seed`) for any randomness.
   - Never mutate `config` (it is a frozen dataclass).

2. **Micro Pure Helpers**: Decompose the logic inside your phase into small, pure functions (like `clean_email_task` in `text_cleaner.py`) that operate on single strings, records, or lists. This makes each sub-problem independently inspectable and unit-testable.

## Running & Inspecting Your Phase

```python
from src.data_preprocessing import PipelineConfig, build_pipeline
from src.data_preprocessing.io import load_raw_bipia
from src.data_preprocessing.phases import run_phase1_schema, run_phase2_cleaning

# 1. Run the full default pipeline up to your phase, saving snapshots to dataset/interim/
pipeline = build_pipeline(config=PipelineConfig(save_interim=True))
state = pipeline.run(stop_after="run_phase2_cleaning")

# 2. Compose only the steps you need during isolated development
dev_pipeline = build_pipeline(steps=[load_raw_bipia, run_phase1_schema, run_phase2_cleaning])
state = dev_pipeline()

# 3. Inspect per-step timing and record counts
for report in state.history:
    print(report.step_name, f"{report.duration_seconds:.3f}s", report.summary)
```

## Git Branching Workflow (Per Phase)

All 6 phase stub files are already wired into `build_pipeline()` on `data-pipeline`. To implement a phase without merge conflicts:

1. Branch off `data-pipeline`:
   ```bash
   git checkout data-pipeline
   git pull origin data-pipeline
   git checkout -b phase2-cleaning
   ```
2. Edit **only** your phase module (`src/data_preprocessing/phases/phase2_cleaning.py`), any new helper module you need, and your dedicated test file (`tests/test_phase2_cleaning.py`).
3. Run the test suite:
   ```bash
   pytest -q
   ```
4. Rebase on `data-pipeline` if needed and merge back into `data-pipeline`.
