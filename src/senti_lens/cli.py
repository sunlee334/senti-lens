"""Command-line entry points for training, inference, and held-out evaluation."""

import argparse
import json
import sys
from pathlib import Path

import torch

from .analyzer import Analyzer, train
from .data import load_jsonl
from .evaluation import evaluate


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="senti-lens")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads (default: 1)")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Train on a local annotated JSONL file")
    fit.add_argument("data")
    fit.add_argument("checkpoint")
    fit.add_argument("--epochs", type=int, default=24)
    fit.add_argument("--hidden-size", type=int, default=48)
    fit.add_argument("--learning-rate", type=float, default=0.003)
    fit.add_argument("--max-chars", type=int, default=384)
    fit.add_argument("--seed", type=int, default=17)
    fit.add_argument("--contrastive-links", action="store_true",
                     help="Train annotated links to outrank single-role substitutions")
    fit.add_argument("--char-dropout", type=float, default=0.0,
                     help="Probability of replacing a known nonspace character id with UNK during training")
    fit.add_argument("--hangul-jamo", action="store_true",
                     help="Add initial, medial and final jamo embeddings to Hangul syllables")
    fit.add_argument("--verdict-validation", help="Separate annotated JSONL for choosing the verdict confidence threshold")
    infer = commands.add_parser("analyze", help="Analyze one independent query and optional answer")
    infer.add_argument("checkpoint")
    infer.add_argument("query")
    infer.add_argument("--answer")
    infer.add_argument("--spans", action="store_true", help="Include source character offsets")
    verdict = infer.add_mutually_exclusive_group()
    verdict.add_argument("--answer-verdict", action="store_true", help="Include a whole-answer verdict")
    verdict.add_argument("--answer-verdict-only", action="store_true", help="Run only whole-answer classification")
    score = commands.add_parser("evaluate", help="Evaluate a saved checkpoint on held-out JSONL")
    score.add_argument("checkpoint")
    score.add_argument("data")
    for command in (infer, score):
        command.add_argument("--long-input", action="store_true",
                             help="Process full inputs beyond the checkpoint limit")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        if args.command == "train":
            destination = Path(args.checkpoint)
            for source in (args.data, args.verdict_validation):
                if source is not None and destination.exists() and destination.samefile(source):
                    raise ValueError("Training or validation data and checkpoint must be different files.")

            def progress(epoch, loss):
                print(f"epoch {epoch}/{args.epochs}  loss {loss:.5f}", file=sys.stderr)

            model = train(
                load_jsonl(args.data), epochs=args.epochs, hidden_size=args.hidden_size,
                learning_rate=args.learning_rate, max_chars=args.max_chars,
                seed=args.seed, on_epoch=progress,
                contrastive_links=args.contrastive_links, char_dropout=args.char_dropout,
                hangul_jamo=args.hangul_jamo,
                verdict_validation=load_jsonl(args.verdict_validation) if args.verdict_validation else None,
            )
            model.save(args.checkpoint)
            if args.verdict_validation:
                print(f"answer verdict confidence threshold {model.verdict_threshold:.2f}", file=sys.stderr)
            return 0
        model = Analyzer.load(args.checkpoint)
        if args.command == "analyze":
            if args.answer_verdict_only:
                result = {"answer_verdict": model.predict_answer_verdict(
                    args.query, args.answer, long_input=args.long_input,
                )}
            else:
                result = model.analyze(args.query, args.answer, include_spans=args.spans,
                                       long_input=args.long_input, include_answer_verdict=args.answer_verdict)
        else:
            result = evaluate(model, load_jsonl(args.data), long_input=args.long_input)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(2, f"senti-lens: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
