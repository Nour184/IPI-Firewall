"""Shared PromptLocate localization package (Step I Semantic Segmenter + utilities)."""

from .segmenter import (
    DEFAULT_EMBED_CACHE,
    DEFAULT_EMBED_MODEL,
    DEFAULT_TAU_GRID,
    Segment,
    SemanticSegmenter,
    StaticWordEmbedder,
    compute_rouge_l_f1,
    compute_word_f1,
    extract_and_cache_embedding_matrix,
    join_segments,
    pre_split,
    tune_tau,
)

__all__ = [
    "DEFAULT_EMBED_CACHE",
    "DEFAULT_EMBED_MODEL",
    "DEFAULT_TAU_GRID",
    "Segment",
    "SemanticSegmenter",
    "StaticWordEmbedder",
    "compute_rouge_l_f1",
    "compute_word_f1",
    "extract_and_cache_embedding_matrix",
    "join_segments",
    "pre_split",
    "tune_tau",
]
