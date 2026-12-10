# Question-only inputs from TyDi QA

This sample contains ten questions each in English, Korean, Arabic, and Thai from the TyDi QA `primary_task` validation split. Participants wrote questions in their own language without knowing the answers. The upstream task retrieves answers from Wikipedia. The SentiLens sample uses the original questions alone to exercise the missing-answer API. It contains no sentiment annotations or recorded AI answers. [TyDi QA project](https://github.com/google-research-datasets/tydiqa) · [Clark et al., 2020](https://aclanthology.org/2020.tacl-1.30/)

The 40 general-knowledge questions cover geography, culture, language, sports, and other topics. Each comes from a different document. The sample preserves spelling and whitespace and derives each `group_id` from the SHA-256 of the source document URL.

| Language | Questions | Question length in Unicode code points |
| --- | ---: | ---: |
| English | 10 | 34 to 87 |
| Korean | 10 | 13 to 34 |
| Arabic | 10 | 20 to 41 |
| Thai | 10 | 25 to 73 |

## Restore and verify

From the repository root, use `uv` to run the restoration script with its declared PyArrow dependency.

```bash
uv run data/tydi-query-only/restore.py
```

The script downloads the pinned Parquet file, verifies its checksum, and writes `data/tydi-query-only/local/questions.jsonl`. To read an existing Parquet file, pass `--source PATH`. To change the output file, pass `--output PATH`. The manifest records the revision, row positions, and checksums. [Restoration manifest](manifest.json)

The original audit found zero matching normalized questions across the three authored splits and the WildChat pilot after NFKC normalization, case folding, and whitespace normalization. The historical 0.1 checkpoint trained on 104 examples with seed 17 returned a query label and `answer_evaluations=None` for all 40 calls to `Analyzer.analyze(query)`. Sentiment accuracy and the frequency of missing replies in live traffic require separate data.

## Attribution and terms

The source revision is `da78f23f9119363459acbaf46bf89426ff26c259`, checked on December 9, 2026. The dataset card lists Apache-2.0. The repository provides the restoration manifest and keeps the extracted text local. [Pinned dataset card](https://huggingface.co/datasets/google-research-datasets/tydiqa/blob/da78f23f9119363459acbaf46bf89426ff26c259/README.md)
