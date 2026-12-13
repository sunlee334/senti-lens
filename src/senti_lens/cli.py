"""Classify an LLM reply in the context of its question."""

import argparse
import json

from .analyzer import DEFAULT_MAX_CHARS, Analyzer


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="senti-lens", description=__doc__)
    commands = parser.add_subparsers(required=True)
    analyze = commands.add_parser("analyze", help="Classify one reply")
    analyze.add_argument("query", help="The original question")
    analyze.add_argument("--answer", help="The full original answer")
    analyze.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help="Short-input limit in Unicode code points (default: %(default)s)",
    )
    analyze.add_argument("--long-input", action="store_true", help="Process complete over-limit inputs")
    args = parser.parse_args(argv)
    try:
        analyzer = Analyzer(max_chars=args.max_chars)
        result = analyzer.analyze(args.query, args.answer, long_input=args.long_input)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OSError, MemoryError) as error:
        parser.exit(2, f"senti-lens: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
