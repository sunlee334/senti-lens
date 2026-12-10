"""Deterministic, source-grounded sentiment analysis for independent question-answer pairs."""

from .analyzer import ALGORITHM_VERSION, Analyzer
from .data import VerdictAnnotation, load_jsonl
from .evaluation import evaluate

__all__ = ["ALGORITHM_VERSION", "Analyzer", "VerdictAnnotation", "evaluate", "load_jsonl"]
