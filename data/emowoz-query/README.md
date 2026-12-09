# 영어 사용자 감성의 외부 개발 평가

EmoWOZ의 DialMAGE는 사용자가 영어로 예약·검색 대화 시스템과 상호작용한 기록입니다. 발화마다 사람이 부여한 감정 주석과 원저자가 변환한 긍정·부정·중립 라벨이 있습니다. 공개 데이터 추가가 SentiLens의 질문자 감성 판별에 주는 영향을 이 도메인에서 측정했습니다. 원저자는 연구 용도를 명시하며 CC BY-NC 4.0을 적용합니다. 원문과 연구용 가중치는 Git과 배포 패키지에서 제외합니다. [Feng 외, 2022](https://aclanthology.org/2022.lrec-1.436/) · [원본 파일과 라이선스](https://zenodo.org/records/6506504)

## 데이터

| 원본 분할 | 사용한 발화 | 대화 | 부정 | 중립 | 긍정 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 학습 | 180 | 154 | 60 | 60 | 60 |
| 개발 | 464 | 97 | 121 | 334 | 9 |

서로 다른 주석자 세 명이 **원래 감정 범주에서** 전원 일치하고 최종 판정도 같을 때 원본의 `sentiment`를 사용했습니다. 긍정은 만족·기쁨, 부정은 불만·두려움·사과·공격적 감정 등을 포함합니다. 주석자에게 대화 맥락이 있었던 반면 SentiLens에는 현재 사용자 발화만 입력합니다. 답변 평가 라벨은 수집하지 않았습니다. [주석 기준](https://huggingface.co/datasets/hhu-dsml/emowoz/blob/4d6728756402e917a8747daf34a641de97097f78/README.md)

공백뿐인 발화, 384 코드 포인트 초과, 이메일·URL·긴 번호 패턴을 제외했습니다. 분할 안에서 NFKC·대소문자·공백을 정규화한 질문이 같으면 하나를 남기고, 같은 질문에 상충하는 라벨이 있으면 제외했습니다. 학습 발화는 고정 해시 순서로 감성별 60개, 개발 발화는 조건을 통과하고 학습에 쓰인 질문과 다른 것 전부입니다. 학습·개발 대화 ID의 교집합은 0개입니다. 두 분할과 프로젝트 예제·WildChat 파일럿·TyDi 질문 간 정규화 원문 중복도 0건이었습니다. 비슷한 표현이나 예약 업무용 문장 틀은 여러 대화에 나타날 수 있습니다.

## 모델 비교

두 SentiLens 조건은 같은 기본 구조와 24에포크, CPU 스레드 1개, 시드 7·17·41을 사용합니다. 보강 조건은 기존 104행에 영어 사용자 발화 180행을 합쳐 처음부터 학습했습니다. 에포크당 처리한 행과 전체 학습 횟수도 증가했습니다. 각 모델에 동일한 개발 질문 464개를 독립적으로 입력했습니다.

| 모델 | 시드 7 Macro-F1 | 시드 17 Macro-F1 | 시드 41 Macro-F1 |
| --- | ---: | ---: | ---: |
| 기존 SentiLens | 0.275 | 0.287 | 0.264 |
| 영어 발화 보강 SentiLens | 0.440 | 0.435 | 0.474 |

같은 자료에서 학습 질문의 다수 클래스인 중립만 출력하는 기준선은 **0.279**, CardiffNLP XLM-T의 고정 INT8 모델은 **0.562**였습니다. 시드 17 보강 모델은 부정 121개 중 48개를 찾아 기존 5개보다 많았지만, 중립은 334개 중 298개에서 206개로 줄었습니다. 긍정은 9개 중 7개를 찾고 총 43개를 긍정으로 예측했습니다. 개발 자료에 긍정이 있는 대화는 7개여서 이 클래스의 성능 추정에는 불확실성이 큽니다. [모델별 집계](results.json) · [고정 비교 모델](https://huggingface.co/onnx-community/twitter-xlm-roberta-base-sentiment-ONNX/tree/3112e85dea04f0019bf01282916588e3c9dd9bc8)

기존에 작성한 네 언어 개발 예제에서도 같은 체크포인트를 확인했습니다. 아래 값은 언어별 질문 Macro-F1의 세 시드 중앙값입니다.

| 조건 | 영어 | 한국어 | 아랍어 | 태국어 |
| --- | ---: | ---: | ---: | ---: |
| 기존 | 0.463 | 0.886 | 0.417 | 0.822 |
| 영어 발화 보강 | 0.500 | 0.586 | 0.397 | 0.730 |

두 조건 모두 세 시드에서 기존 개발 예제의 정답 답변 평가 24개 중 정확히 일치한 기록은 0개였습니다. 영어 개발 발화에서 관찰한 이득과 다른 세 언어 예제에서의 하락을 함께 고려해, 보강 체크포인트는 연구용으로 보관했습니다. 이 비교에서 EmoWOZ의 공식 테스트 분할을 채점하거나 WildChat의 정답을 추정하지 않았습니다.

한국어·아랍어·태국어도 실제 대화에서 **질문자가 표현한 감성**에 맞춰 공개 자료를 검토했습니다.

| 언어 | 확인한 자료와 판정 |
| --- | --- |
| 한국어 | 감성대화 앱 발화에 음성 기반 감정 주석과 음성인식 텍스트가 있습니다. 다운로드 승인이 필요하며 이번 텍스트 평가에는 사용하지 않았습니다. [AI Hub 원본](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=263) |
| 아랍어 | WASIL에서 실제 사용자가 남긴 좋아요·싫어요는 AI의 답변에 대한 반응입니다. 이 값으로 앞선 질문자의 감정을 결정할 수 없습니다. [WASIL 데이터 카드](https://huggingface.co/datasets/QCRI/WASIL) |
| 태국어 | Wisesight는 소셜미디어 글에 감성을 주석했고 질문을 별도 클래스로 취급합니다. 질문 자체의 긍정·부정·중립을 검증할 라벨은 없습니다. [Wisesight 원본](https://github.com/PyThaiNLP/wisesight-sentiment) |

## 재현

저장소 루트에서 원본의 고정 버전을 내려받습니다. 다음 예시는 저장소에 이 데이터를 처음 복원할 때 사용하는 명령입니다. `prepare.py`는 두 원본의 SHA-256을 확인하고 새 출력 디렉터리에 씁니다.

```bash
srcdir=$(mktemp -d)
for name in emowoz-dialmage.json data-split.json; do
  curl -fLsS "https://zenodo.org/records/6506504/files/$name?download=1" -o "$srcdir/$name"
done
python data/emowoz-query/prepare.py "$srcdir" data/emowoz-query/local
```

연구용 시드 17 결과는 아래 명령으로 재현합니다. 시드별 비교는 매번 별도 체크포인트 이름과 `--seed`를 사용합니다. Cardiff를 함께 채점할 때는 비교 명령에 `--cardiff-dir`로 다운로드한 고정 모델 경로를 지정합니다.

```bash
workdir=$(mktemp -d)
cat examples/train.jsonl data/emowoz-query/local/train.jsonl > "$workdir/combined.jsonl"
senti-lens train examples/train.jsonl "$workdir/base.pt" --seed 17
senti-lens train "$workdir/combined.jsonl" "$workdir/augmented.pt" --seed 17
python examples/compare_queries.py examples/train.jsonl data/emowoz-query/local/dev.jsonl "$workdir/base.pt"
python examples/compare_queries.py "$workdir/combined.jsonl" data/emowoz-query/local/dev.jsonl "$workdir/augmented.pt"
senti-lens evaluate "$workdir/augmented.pt" examples/eval.jsonl
```
