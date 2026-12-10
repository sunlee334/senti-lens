# English query sentiment on EmoWOZ DialMAGE

DialMAGE contains English user utterances from conversations with booking and search systems. EmoWOZ provides human emotion annotations and the original authors' mapping to positive, neutral, and negative sentiment. This experiment measures how training with those utterances affects SentiLens on English requests in the same domain. The source specifies research use and a CC BY-NC 4.0 license. Keep restored text and research checkpoints local. [Feng et al., 2022](https://aclanthology.org/2022.lrec-1.436/) · [Source files and license](https://zenodo.org/records/6506504)

## Data and annotation

| Upstream split | Utterances used | Dialogues | Negative | Neutral | Positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 180 | 154 | 60 | 60 | 60 |
| Development | 464 | 97 | 121 | 334 | 9 |

The selection uses the source `sentiment` when all three reviewers agreed on the original emotion category and the final adjudication matched. Positive includes satisfaction and excitement. Negative includes dissatisfaction, fear, apologies, and abusive emotion. The source reviewers had dialogue context. SentiLens receives the current user utterance alone. These rows have query labels only. [EmoWOZ annotation guide](https://huggingface.co/datasets/hhu-dsml/emowoz/blob/4d6728756402e917a8747daf34a641de97097f78/README.md)

The preparation script excludes blank utterances, text longer than 384 code points, and matches for email, URL, or long-number patterns. Within each split, it collapses questions that match after NFKC normalization, case folding, and whitespace normalization. It excludes questions with conflicting labels. The training sample uses the first 60 utterances per sentiment in fixed hash order. Development includes all eligible utterances whose normalized questions are absent from training.

The training and development subsets share no dialogue IDs. The original split audit also found zero normalized question matches across these subsets, the authored examples, the WildChat pilot, and the TyDi questions. Similar wording and booking templates can recur across dialogues.

## Reproduce the experiment

Run from the repository root after installing SentiLens. The preparation script verifies SHA-256 for both upstream files and writes to a new output directory.

```bash
srcdir=$(mktemp -d)
for name in emowoz-dialmage.json data-split.json; do
  curl -fLsS "https://zenodo.org/records/6506504/files/$name?download=1" -o "$srcdir/$name"
done
python data/emowoz-query/prepare.py "$srcdir" data/emowoz-query/local
```

Train and score the seed-17 models with the following commands. Use distinct checkpoint filenames and pass `--seed 7` or `--seed 41` for the other runs. To score Cardiff on the same development split, add `--cardiff-dir` and the path to the pinned model to each comparison command. [Comparison model setup](../../README.md#query-sentiment-and-opinion-extraction)

```bash
workdir=$(mktemp -d)
cat examples/train.jsonl data/emowoz-query/local/train.jsonl > "$workdir/combined.jsonl"
senti-lens train examples/train.jsonl "$workdir/base.pt" --seed 17
senti-lens train "$workdir/combined.jsonl" "$workdir/augmented.pt" --seed 17
python examples/compare_queries.py examples/train.jsonl data/emowoz-query/local/dev.jsonl "$workdir/base.pt"
python examples/compare_queries.py "$workdir/combined.jsonl" data/emowoz-query/local/dev.jsonl "$workdir/augmented.pt"
senti-lens evaluate "$workdir/augmented.pt" examples/eval.jsonl
```

## Results

Both conditions used the default architecture, 24 epochs, and one CPU thread. Each augmented run trained from scratch on the 104 authored examples plus 180 English utterances. Adding rows also increased the number of training updates. All models saw the same 464 development questions.

| SentiLens training data | Macro F1, seed 7 | Macro F1, seed 17 | Macro F1, seed 41 |
| --- | ---: | ---: | ---: |
| Authored examples | 0.275 | 0.287 | 0.264 |
| Authored examples and DialMAGE | 0.440 | 0.435 | 0.474 |

Always predicting the training majority class, neutral, gave 0.279. The pinned CardiffNLP XLM-T INT8 model scored 0.562. At seed 17, augmentation raised negative recall from 5/121 to 48/121 and lowered neutral recall from 298/334 to 206/334. The augmented model found 7 of 9 positives and made 43 positive predictions. The nine positives come from only seven development dialogues. [Results by model](results.json) · [Pinned comparison model](https://huggingface.co/onnx-community/twitter-xlm-roberta-base-sentiment-ONNX/tree/3112e85dea04f0019bf01282916588e3c9dd9bc8)

The same checkpoints gave the following median query Macro F1 across three seeds on the authored multilingual development examples.

| Training data | English | Korean | Arabic | Thai |
| --- | ---: | ---: | ---: | ---: |
| Authored examples | 0.463 | 0.886 | 0.417 | 0.822 |
| Authored examples and DialMAGE | 0.500 | 0.586 | 0.397 | 0.730 |

Both conditions matched zero of 24 reference opinion records for all three seeds. The augmented checkpoints remain research artifacts. These results cover the development splits only.

## Other candidate sources

The following sources were considered for evaluating the question writer's sentiment in other languages.

| Language | Source and label coverage |
| --- | --- |
| Korean | AI Hub's emotional dialogue app data includes speech emotion annotations and speech-recognition text. Download approval is required. This experiment did not use the data. [AI Hub](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=263) |
| Arabic | WASIL's likes and dislikes measure reactions to the assistant's answer. The preceding question has no corresponding question-writer sentiment label. [WASIL dataset card](https://huggingface.co/datasets/QCRI/WASIL) |
| Thai | Wisesight labels social media posts and treats questions as a separate class. Those questions have no three-way query sentiment label. [Wisesight source](https://github.com/PyThaiNLP/wisesight-sentiment) |
