"""Compare query classifiers on the same annotated questions. See README for usage."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from senti_lens import Analyzer, load_jsonl
from senti_lens.data import LABELS, LANGUAGES, prepare_examples
from senti_lens.evaluation import _classification


class ReferenceInputTooLong(ValueError):
    """The complete encoded question exceeds the reference model's token limit."""


def cardiff_predictor(directory):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    labels = config["id2label"]
    if set(labels.values()) != set(LABELS):
        raise ValueError("The reference model must use the three SentiLens labels.")
    if config["model_type"] != "xlm-roberta":
        raise ValueError("The reference classifier must be an XLM-RoBERTa model.")
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    # XLM-R assigns the first non-pad token position pad_token_id + 1.
    token_limit = config["max_position_embeddings"] - config["pad_token_id"] - 1
    if tokenizer.truncation is not None:
        token_limit = min(token_limit, tokenizer.truncation["max_length"])
    tokenizer.no_truncation()
    tokenizer.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(directory / "onnx" / "model_int8.onnx"),
                                   sess_options=options, providers=["CPUExecutionProvider"])

    def predict(query):
        encoded = tokenizer.encode(query, add_special_tokens=True)
        if len(encoded.ids) > token_limit:
            raise ReferenceInputTooLong(
                f"Question has {len(encoded.ids)} tokens including special tokens, "
                f"exceeding the reference limit of {token_limit}."
            )
        columns = {"input_ids": encoded.ids, "attention_mask": encoded.attention_mask,
                   "token_type_ids": encoded.type_ids}
        inputs = {x.name: np.array([columns[x.name]], dtype=np.int64) for x in session.get_inputs()}
        logits = session.run(None, inputs)[0][0]
        if logits.shape != (len(LABELS),) or not np.isfinite(logits).all():
            raise ValueError("Unexpected output from the reference classifier.")
        return labels[str(int(logits.argmax()))]

    return predict


def _coverage(labeled, skipped_by_reason):
    skipped = sum(skipped_by_reason.values())
    return {"labeled": labeled, "scored": labeled - skipped, "skipped": skipped,
            "skipped_by_reason": dict(skipped_by_reason)}


def compare(train_rows, scoring_rows, analyzer, reference=None, *, long_input=False):
    """Score all methods on the same complete questions, counting the first limit hit."""
    train_rows, scoring_rows = prepare_examples(train_rows), prepare_examples(scoring_rows)
    training_groups = analyzer.training_groups.union(r.group_id for r in train_rows)
    if any(r.group_id in training_groups for r in scoring_rows):
        raise ValueError("Evaluation groups overlap with training.")
    training = defaultdict(Counter)
    overall = Counter()
    for row in train_rows:
        if row.query_sentiment is not None:
            training[row.query_language][row.query_sentiment] += 1
            overall[row.query_sentiment] += 1
    if not overall:
        raise ValueError("Majority baseline needs labeled training questions.")

    methods = {"majority": defaultdict(Counter), "senti_lens": defaultdict(Counter)}
    if reference is not None:
        methods["cardiff_int8"] = defaultdict(Counter)
    labeled = Counter()
    skipped_by_language = defaultdict(Counter)
    char_limit = getattr(analyzer, "max_chars", None)
    options = {"long_input": True} if long_input else {}
    for row in scoring_rows:
        if row.query_sentiment is None:
            continue
        lang, gold = row.query_language, row.query_sentiment
        labeled[lang] += 1
        if not long_input and char_limit is not None and len(row.query) > char_limit:
            skipped_by_language[lang]["senti_lens_char_limit"] += 1
            continue
        if reference is not None:
            try:
                reference_label = reference(row.query)
            except ReferenceInputTooLong:
                skipped_by_language[lang]["cardiff_token_limit"] += 1
                continue
            methods["cardiff_int8"][lang][gold, reference_label] += 1
        counts = training[lang] or overall
        majority = max(LABELS, key=lambda label: counts[label])
        methods["majority"][lang][gold, majority] += 1
        methods["senti_lens"][lang][gold, analyzer.predict_records(row.query, **options)[0]] += 1
    report = {name: {lang: _classification(by_language[lang]) for lang in LANGUAGES
                     if lang in by_language} for name, by_language in methods.items()}
    report["coverage"] = {
        "total": _coverage(sum(labeled.values()), sum(skipped_by_language.values(), Counter())),
        "languages": {lang: _coverage(labeled[lang], skipped_by_language[lang]) for lang in LANGUAGES},
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train")
    parser.add_argument("evaluation")
    parser.add_argument("checkpoint")
    parser.add_argument("--cardiff-dir", type=Path, help="Local Cardiff XLM-T ONNX INT8 export")
    parser.add_argument("--long-input", action="store_true",
                        help="Use SentiLens long-input inference for complete questions.")
    args = parser.parse_args()
    reference = cardiff_predictor(args.cardiff_dir) if args.cardiff_dir else None
    report = compare(load_jsonl(args.train), load_jsonl(args.evaluation),
                     Analyzer.load(args.checkpoint), reference, long_input=args.long_input)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
