"""Trainable sentiment analysis for independent query and answer pairs."""

from .analyzer import Analyzer, train
from .data import load_jsonl
from .evaluation import evaluate

__all__ = ["Analyzer", "evaluate", "load_jsonl", "train"]
