"""Composable preprocessing pipeline runner and ``build_pipeline`` factory.

Usage::

    from src.data_preprocessing import PipelineConfig, build_pipeline

    # Full default BIPIA pipeline (loader + Phases 1..6)
    pipeline = build_pipeline()
    state = pipeline.run()

    # Inspect up to a specific phase with interim snapshots saved
    pipeline = build_pipeline(config=PipelineConfig(save_interim=True))
    state = pipeline.run(stop_after="run_phase2_cleaning")

    # Compose a custom subset of phase functions for isolated development
    from src.data_preprocessing.io import load_raw_bipia
    from src.data_preprocessing.phases import run_phase1_schema

    mini = build_pipeline(steps=[load_raw_bipia, run_phase1_schema])
    state = mini.run()
"""

from __future__ import annotations

import logging
import time
from typing import Sequence

from .io import load_raw_bipia, save_interim_snapshot
from .phases import (
    run_phase1_schema,
    run_phase2_cleaning,
    run_phase3_splitting,
    run_phase4_pairing,
    run_phase5_tokenization,
    run_phase6_verify,
)
from .types import PipelineConfig, PipelineState, PipelineStep, StepReport

logger = logging.getLogger(__name__)


def default_steps() -> tuple[PipelineStep, ...]:
    """Return the canonical BIPIA preprocessing step sequence from the blueprint."""
    return (
        load_raw_bipia,
        run_phase1_schema,
        run_phase2_cleaning,
        run_phase3_splitting,
        run_phase4_pairing,
        run_phase5_tokenization,
        run_phase6_verify,
    )


class Pipeline:
    """Sequential, inspectable runner for composable preprocessing step functions."""

    def __init__(
        self,
        steps: Sequence[PipelineStep],
        config: PipelineConfig | None = None,
    ) -> None:
        if not steps:
            raise ValueError("Pipeline requires at least one step function.")
        self._steps: tuple[PipelineStep, ...] = tuple(steps)
        self.config: PipelineConfig = config or PipelineConfig()

    @property
    def steps(self) -> tuple[PipelineStep, ...]:
        """Ordered tuple of step callables in this pipeline."""
        return self._steps

    @property
    def step_names(self) -> tuple[str, ...]:
        """Ordered tuple of step function names."""
        return tuple(self._resolve_step_name(step) for step in self._steps)

    @staticmethod
    def _resolve_step_name(step: PipelineStep) -> str:
        return getattr(step, "__name__", step.__class__.__name__)

    def _slice_steps(
        self,
        start_from: str | None = None,
        stop_after: str | None = None,
    ) -> tuple[PipelineStep, ...]:
        names = self.step_names
        start_idx = 0
        end_idx = len(self._steps)

        if start_from is not None:
            if start_from not in names:
                raise ValueError(
                    f"Unknown start_from step '{start_from}'. Available: {names}"
                )
            start_idx = names.index(start_from)

        if stop_after is not None:
            if stop_after not in names:
                raise ValueError(
                    f"Unknown stop_after step '{stop_after}'. Available: {names}"
                )
            end_idx = names.index(stop_after) + 1

        if start_idx >= end_idx:
            raise ValueError(
                f"start_from='{start_from}' occurs after stop_after='{stop_after}'."
            )

        return self._steps[start_idx:end_idx]

    def run(
        self,
        initial_state: PipelineState | None = None,
        *,
        config: PipelineConfig | None = None,
        start_from: str | None = None,
        stop_after: str | None = None,
    ) -> PipelineState:
        """Execute steps sequentially, recording telemetry and optional interim snapshots."""
        active_config = config or self.config
        state = initial_state if initial_state is not None else PipelineState()
        selected_steps = self._slice_steps(
            start_from=start_from,
            stop_after=stop_after,
        )

        for step in selected_steps:
            name = self._resolve_step_name(step)
            logger.info("Running pipeline step: %s", name)
            t0 = time.perf_counter()
            state = step(state, active_config)
            if not isinstance(state, PipelineState):
                raise TypeError(
                    f"Step '{name}' must return a PipelineState, got {type(state).__name__}."
                )
            elapsed = time.perf_counter() - t0

            interim_path = None
            if active_config.save_interim:
                interim_path = save_interim_snapshot(
                    state=state,
                    step_name=name,
                    interim_dir=active_config.interim_dir,
                )

            report = StepReport(
                step_name=name,
                duration_seconds=elapsed,
                summary=state.summary(),
                interim_path=interim_path,
            )
            state.history.append(report)
            logger.info(
                "Finished step %s in %.3fs | %s",
                name,
                elapsed,
                report.summary,
            )

        return state

    def __call__(
        self,
        initial_state: PipelineState | None = None,
        **kwargs,
    ) -> PipelineState:
        """Allow invoking the pipeline directly as ``pipeline(state)``."""
        return self.run(initial_state=initial_state, **kwargs)


def build_pipeline(
    steps: Sequence[PipelineStep] | None = None,
    config: PipelineConfig | None = None,
) -> Pipeline:
    """Compose preprocessing step functions into an inspectable ``Pipeline``.

    Args:
        steps: Optional ordered sequence of callables matching
            ``(state: PipelineState, config: PipelineConfig) -> PipelineState``.
            When ``None``, uses the canonical BIPIA 6-phase sequence
            (``load_raw_bipia`` followed by ``run_phase1_schema`` through
            ``run_phase6_verify``).
        config: Optional ``PipelineConfig`` instance. Defaults to
            ``PipelineConfig()`` when omitted.

    Returns:
        A callable ``Pipeline`` runner.
    """
    resolved_steps = default_steps() if steps is None else steps
    return Pipeline(steps=resolved_steps, config=config)
