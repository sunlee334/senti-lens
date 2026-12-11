"""Analyze a single input or score the algorithm on reviewed JSONL."""

import argparse
import json

from .analyzer import DEFAULT_MAX_CHARS, Analyzer
from .data import load_jsonl
from .evaluation import evaluate


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="senti-lens",
        description=__doc__,
        epilog="Pass the original question and the LLM reply directly.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    infer = commands.add_parser("analyze", help="Classify an LLM reply in the context of its question")
    infer.add_argument("query")
    infer.add_argument("--answer", help="The full original answer")
    score = commands.add_parser("evaluate", help="Compare independent predictions with reviewed JSONL")
    score.add_argument("data")
    for command in (infer, score):
        command.add_argument(
            "--max-chars",
            type=int,
            default=DEFAULT_MAX_CHARS,
            help="Short-input limit in Unicode code points (default: %(default)s)",
        )
        command.add_argument("--long-input", action="store_true", help="Process complete over-limit inputs")
    args = parser.parse_args(argv)
    try:
        analyzer = Analyzer(max_chars=args.max_chars)
        if args.command == "evaluate":
            result = evaluate(analyzer, load_jsonl(args.data), long_input=args.long_input)
        else:
            result = analyzer.analyze(
                args.query,
                args.answer,
                long_input=args.long_input,
            )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OSError, MemoryError) as error:
        parser.exit(2, f"senti-lens: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
