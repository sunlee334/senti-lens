"""Trainable sentiment analysis for independent query and answer pairs."""

from .analyzer import Analyzer, train
from .data import VerdictAnnotation, load_jsonl
from .evaluation import evaluate

__all__ = ["Analyzer", "VerdictAnnotation", "evaluate", "load_jsonl", "train"]
