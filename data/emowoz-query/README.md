# English query sentiment on EmoWOZ DialMAGE

DialMAGE contains English user utterances from conversations with booking and search systems. EmoWOZ provides human emotion annotations and the original authors' mapping to positive, neutral, and negative sentiment. Use the development utterances to evaluate the question writer’s sentiment on English requests in this domain. The source specifies research use and a CC BY-NC 4.0 license. Keep restored text local. [Feng et al., 2022](https://aclanthology.org/2022.lrec-1.436/) · [Source files and license](https://zenodo.org/records/6506504)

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

Score the development questions with the installed rules.

```bash
senti-lens evaluate data/emowoz-query/local/dev.jsonl --long-input
```

The repository also preserves aggregate results for the earlier checkpoint-based experiment. Those results use the 0.1 implementation. [Historical results](results.json) · [Original reproduction instructions](https://github.com/sunlee334/senti-lens/blob/47e7d5e2021e0c35a8772c7c18d42b962adab4c1/data/emowoz-query/README.md)

## Other candidate sources

The following sources were considered for evaluating the question writer's sentiment in other languages.

| Language | Source and label coverage |
| --- | --- |
| Korean | AI Hub's emotional dialogue app data includes speech emotion annotations and speech-recognition text. Download approval is required. This experiment did not use the data. [AI Hub](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=263) |
| Arabic | WASIL's likes and dislikes measure reactions to the assistant's answer. The preceding question has no corresponding question-writer sentiment label. [WASIL dataset card](https://huggingface.co/datasets/QCRI/WASIL) |
| Thai | Wisesight labels social media posts and treats questions as a separate class. Those questions have no three-way query sentiment label. [Wisesight source](https://github.com/PyThaiNLP/wisesight-sentiment) |
