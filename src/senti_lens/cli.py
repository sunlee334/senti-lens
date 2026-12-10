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
        epilog="Version 0.2 runs directly on text. Omit the old checkpoint argument.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    infer = commands.add_parser("analyze", help="Analyze one question and optional answer")
    infer.add_argument("query")
    infer.add_argument("--answer", help="The full original answer")
    infer.add_argument("--spans", action="store_true", help="Include source offsets for extracted opinions")
    modes = infer.add_mutually_exclusive_group()
    modes.add_argument("--answer-verdict", action="store_true", help="Include the whole-answer verdict")
    modes.add_argument(
        "--answer-verdict-only", action="store_true", help="Return only the whole-answer verdict"
    )
    score = commands.add_parser("evaluate", help="Compare independent predictions with reviewed JSONL")
    score.add_argument("data")
    for command in (infer, score):
        command.add_argument("extra_positional", nargs="?", help=argparse.SUPPRESS)
        command.add_argument(
            "--max-chars",
            type=int,
            default=DEFAULT_MAX_CHARS,
            help="Short-input limit in Unicode code points (default: %(default)s)",
        )
        command.add_argument("--long-input", action="store_true", help="Process complete over-limit inputs")
    args = parser.parse_args(argv)
    if args.extra_positional is not None:
        parser.error(
            "Expected one positional argument. SentiLens 0.2 does not accept a checkpoint. "
            "Pass the question to analyze or the JSONL path to evaluate."
        )
    try:
        analyzer = Analyzer(max_chars=args.max_chars)
        if args.command == "evaluate":
            result = evaluate(analyzer, load_jsonl(args.data), long_input=args.long_input)
        elif args.answer_verdict_only:
            result = {
                "answer_verdict": analyzer.predict_answer_verdict(
                    args.query, args.answer, long_input=args.long_input
                )
            }
        else:
            result = analyzer.analyze(
                args.query,
                args.answer,
                include_spans=args.spans,
                include_answer_verdict=args.answer_verdict,
                long_input=args.long_input,
            )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OSError, MemoryError) as error:
        parser.exit(2, f"senti-lens: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
