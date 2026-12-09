# SentiLens

SentiLens는 하나의 질문과 선택적인 AI 답변을 받아 두 가지를 분석하는 Python 라이브러리입니다. 질문에서는 질문자 자신의 감정이나 의견을 `positive`, `negative`, `neutral` 중 하나로 판별합니다. 답변에서는 AI가 내린 판단마다 대상, 항목, 감성, 원문 근거를 반환합니다. 영어·한국어·아랍어·태국어 모두 같은 API를 사용합니다.

모델은 문자 단위 양방향 GRU와 구간·연결 분류기로 구성됩니다. 사용자 데이터에서 어휘와 가중치를 처음부터 학습합니다. 저장소의 소규모 예제는 설치, 학습, 평가를 직접 실행하기 위한 자료입니다.

Each call analyzes one user query and an optional AI answer. The query classifier predicts the speaker’s sentiment. The answer extractor returns the target, aspect, sentiment and supporting quote for each opinion. Train your own CPU checkpoint with the bundled examples or your annotated JSONL.

**현재 성능** · 저장소에는 소스 코드와 학습 예제가 들어 있습니다. 동봉 예제로 학습한 모델은 보류 질문 36건에서 언어별 Macro-F1 0.479~0.859를 기록했습니다. 같은 모델이 답변의 대상·항목·근거·감성을 모두 맞힌 기록은 정답 20건 중 0건이었습니다. 자신의 도메인에서 쓸 때는 검수한 답변으로 추출 성능을 별도로 확인하세요. [언어별 비교 결과](#최종-예제와-공개-모델-비교)

[설치와 첫 실행](#설치와-첫-실행) · [Python에서 사용하기](#python에서-사용하기) · [데이터 형식](#자기-데이터에-라벨-붙이기) · [평가 보고서](#평가-보고서-해석) · [공개 데이터](#공개-데이터와-이용-조건) · [기여와 검증](#개발-환경에서-검증하기)

## 설치와 첫 실행

Python 3.10 이상과 PyTorch 2.6 이상을 사용합니다. 새 가상환경에서 설치하면 `pip`가 PyTorch도 설치합니다. 아래는 macOS·Linux 셸 예제입니다. Windows PowerShell에서는 가상환경 활성화 줄을 `.\.venv\Scripts\Activate.ps1`로 바꾸세요.

```bash
git clone https://github.com/sunlee334/senti-lens.git
cd senti-lens
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

저장소 루트에서 다음 명령을 실행하면 예제로 체크포인트를 만들고, 질문 단독 분석과 답변을 포함한 분석을 각각 실행한 뒤, 개발 자료의 평가 보고서를 저장합니다. 예제 실행에는 외부 데이터, API 키, 서버 또는 데이터베이스가 필요하지 않습니다.

```bash
mkdir -p artifacts
senti-lens train examples/train.jsonl artifacts/sentiment.pt --epochs 24 --seed 17
senti-lens analyze artifacts/sentiment.pt '그건 어때?'
senti-lens analyze artifacts/sentiment.pt '그건 어때?' --answer '추천하기 어려워요.' --spans
senti-lens evaluate artifacts/sentiment.pt examples/eval.jsonl > artifacts/report.json
```

`train`은 에포크와 손실을 표준 오류에 씁니다. `analyze`와 `evaluate`는 표준 출력에 JSON을 씁니다. 체크포인트는 학습한 가중치·문자 어휘·설정·학습 그룹 ID를 담습니다. 다른 프로젝트로 옮길 때 이 파일을 함께 전달하세요.

## Python에서 사용하기

다른 프로젝트의 가상환경에서는 GitHub에서 라이브러리를 직접 설치할 수 있습니다. 아래 명령의 `main`을 사용할 커밋 SHA로 바꾸면 동일한 버전을 다시 설치할 수 있습니다.

```bash
python -m pip install "senti-lens @ git+https://github.com/sunlee334/senti-lens.git@main"
```

위에서 만든 체크포인트를 프로세스 시작 시 한 번 로드하고 요청마다 `analyze`를 호출합니다. 각 호출은 현재 질문과 답변만 사용합니다. 추론할 때 언어 코드를 전달할 필요가 없습니다.

```python
from senti_lens import Analyzer

analyzer = Analyzer.load("artifacts/sentiment.pt")
result = analyzer.analyze("이 램프는 어때요?", "밝기는 좋지만 가격은 비싸요.", include_spans=True)
print(result["query_sentiment"])
for opinion in result["answer_evaluations"]:
    print(opinion["target"], opinion["aspect"], opinion["sentiment"], opinion["evidence"])

question_only = analyzer.analyze("هل تنصح بهذا المصباح؟")
assert question_only["answer_evaluations"] is None
```

학습과 평가도 Python에서 실행할 수 있습니다. 아래의 예제 파일 경로를 자신의 학습·개발 JSONL로 바꾸세요.

```python
from senti_lens import evaluate, load_jsonl, train

model = train(load_jsonl("examples/train.jsonl"), epochs=24, seed=17)
model.save("artifacts/sentiment.pt")
report = evaluate(model, load_jsonl("examples/eval.jsonl"))
print(report["languages"]["ko"]["query"]["macro_f1"])
print(report["languages"]["ko"]["answer"]["inference"]["all"])
```

## 분석 결과 읽기

다음은 “그건 어때?”와 “추천하기 어려워요.”의 **정답 예시**입니다. 실제 예측은 학습한 체크포인트에 따라 달라집니다.

```json
{
  "query_sentiment": "neutral",
  "answer_evaluations": [
    {"target": null, "aspect": null, "sentiment": "negative", "evidence": "추천하기 어려워요"}
  ]
}
```

| 입력 상황 | 결과 |
| --- | --- |
| 답변을 생략하거나 빈 문자열·공백만 제공 | 쿼리 감성은 판별하고 `answer_evaluations`는 `null` |
| 답변을 제공했고 모델이 추출한 평가가 0건 | 빈 배열 `[]`. 실제 판단을 모델이 놓친 경우도 포함 |
| “보통 수준이에요”처럼 명시적인 중립 평가 | 해당 근거와 `neutral` 한 건 |
| 대상은 알 수 있으나 평가가 종합 판단임 | 대상 원문과 `aspect: null` |
| 평가 대상이 불분명함 | `target: null`과 함께 근거와 감성을 보존 |

`include_spans=True`는 각 항목에 `spans`를 추가합니다. `source`가 가리키는 원문에서 `text[start:end]`를 취하면 표시된 문자열과 같습니다. 오프셋은 0부터 시작하는 Python 유니코드 코드 포인트 단위이며 끝 위치는 포함하지 않습니다. 반복된 같은 문구도 등장 위치로 구별합니다.

## 자기 데이터에 라벨 붙이기

UTF-8 JSONL에 입력 쌍마다 JSON 객체 한 줄을 씁니다. 아래 세 줄은 각각 답변 속 판단의 대상이 질문에만 있는 경우, 답변을 받지 못한 경우, 답변을 검수하여 평가가 없다고 판정한 경우입니다.

```json
{"group_id":"sample-a","query_language":"en","answer_language":"en","query":"A?","answer":"Quite good.","query_sentiment":"neutral","answer_evaluations":[{"target":{"source":"query","start":0,"end":1},"aspect":null,"evidence":{"source":"answer","start":0,"end":10},"sentiment":"positive"}]}
{"group_id":"sample-b","query_language":"ko","query":"기대돼요!","query_sentiment":"positive"}
{"group_id":"sample-c","query_language":"th","answer_language":"th","query":"เปิดกี่โมง","answer":"เปิดเวลาเก้าโมง","query_sentiment":"neutral","answer_evaluations":[]}
```

| 필드 | 언제 기록하는가 |
| --- | --- |
| `group_id`, `query`, `query_language` | 모든 행에 필요합니다. 공백뿐인 질문은 거부합니다. |
| `answer`, `answer_language` | 답변이 있으면 원문과 언어를 함께 기록합니다. 답변이 없으면 둘 다 생략하거나 `null`로 둡니다. |
| `query_sentiment` | 검수한 질문의 `negative`, `neutral`, `positive` 중 하나입니다. |
| `answer_evaluations` | 답변 전체를 검수하면 배열을 씁니다. 답변이 있지만 미검수 상태이면 이 키를 생략합니다. |
| 평가 한 건의 `target`, `aspect`, `evidence`, `sentiment` | 네 키가 모두 필요합니다. 대상과 항목은 원문 구간 또는 `null`, 근거는 답변의 원문 구간, 감성은 세 라벨 중 하나입니다. |

- **질문**에는 질문자가 직접 표현한 감정과 의견을 포함합니다. 타인의 말만 인용하면 중립입니다. 두 사람의 감정이 다르면 질문자 것을 사용합니다. 혼합 감정은 우세한 쪽을 고릅니다. 검수 후에도 동률이면 `"query_review": "tie"`를 적고 `query_sentiment`는 생략하거나 `null`로 둡니다. 두 필드가 모두 비어 있으면 동률 여부는 미상입니다. 동률인 질문은 학습·채점에서 제외하고 같은 행의 검수된 답변은 사용합니다.
- **답변**에는 AI가 직접 내렸거나 명시적으로 동의한 평가를 모두 기록합니다. 종합 판단과 항목 판단이 모두 표현됐으면 각각 기록합니다. 한 판단을 여러 이유로 뒷받침하면 한 건, 조건이나 판단이 다르면 별도 건입니다. 같은 근거를 여러 대상이 공유하면 대상마다 감성을 정합니다. 사실만 설명한 비교나 단순 인용은 평가 목록에 넣지 않습니다.
- **원문 구간**은 번역이나 공백 정규화 전에 표시합니다. 근거는 답변에서 부정·조건·비교 방향을 보존하는 최소 연속 구간으로 잡고 단순 종결 마침표는 제외합니다. 항목에는 실제 원문의 설명구도 쓸 수 있습니다. 대상은 답변의 명시적 이름을 우선하고, 생략됐으면 현재 쿼리에서 하나로 식별할 수 있을 때 연결합니다.
- **검수 상태**는 손실 계산에 영향을 줍니다. 답변을 수집하지 않았으면 `answer`를 생략하거나 `null`로 둡니다. 답변을 수집했지만 전체를 검수하지 않았으면 `answer_evaluations` 키를 생략합니다. 전체를 확인해서 평가가 없으면 `[]`를 명시합니다. 외부 데이터의 `other`는 개별 검수 후 세 감성 중 하나로 주석합니다.
- **언어와 그룹**은 `query_language`와 답변이 있을 때의 `answer_language`에 각각 `en`, `ko`, `ar`, `th` 또는 주 언어를 정하기 어려운 `mixed`를 사용합니다. 원문·번역·변형에는 같은 `group_id`를 부여하고 그룹 전체를 하나의 분할에 넣으세요. 평가기는 학습에 쓴 그룹이 평가 자료에 다시 등장하면 오류를 냅니다.
- **선택 주석**인 `query_holder`는 감정의 주체를 `self`, `other`, `both`로 구분합니다. `answer_kind: "factual_only"`는 사실 설명만 담았다고 검수한 빈 목록에 붙입니다. 검수된 답변에서 하나 이상의 평가 대상이 질문에만 이름으로 등장하면 `query_only_target: true`, 해당 대상이 없으면 `false`로 표시합니다. 이 선택 항목을 생략하면 그 행은 전체 지표에는 기여하고 질문 단독 대상 하위집단에서는 빠집니다.
- **같은 원문을 여러 번 검수할 때** 같은 그룹·원문 질문·원문 답변에 대해 한 행에서 질문을, 다른 행에서 답변을 검수했다면 합쳐서 한 번만 사용합니다. 감성이나 답변 평가 목록이 충돌하거나 동일한 행을 반복하면 관련 행 번호와 함께 오류를 냅니다. 평가 목록 순서만 바꿔도 중복입니다. 직접 구성한 `Example`을 `train`·`evaluate`에 전달해도 같은 규칙을 적용합니다.

## CLI 옵션

| 명령 | 주요 옵션과 기본값 |
| --- | --- |
| `senti-lens train DATA CHECKPOINT` | `--epochs 24`, `--hidden-size 48`, `--learning-rate 0.003`, `--max-chars 384`, `--seed 17`. 검수한 입력의 길이와 분할을 확인한 뒤 학습합니다. |
| `senti-lens analyze CHECKPOINT QUERY` | `--answer TEXT`로 답변을 전달하고 `--spans`로 원문 위치를 확인합니다. `--long-input`은 체크포인트 한도를 초과하는 입력을 처리합니다. |
| `senti-lens evaluate CHECKPOINT DATA` | 그룹이 분리된 JSONL을 채점합니다. 긴 입력을 포함하면 `--long-input`을 지정합니다. |

CPU 스레드 수는 기본 1개입니다. 바꿀 때는 `senti-lens --threads 4 train ...`처럼 하위 명령 앞에 지정하세요. 각 명령의 전체 옵션은 `senti-lens train --help`와 같은 형식으로 확인합니다.

## 평가 보고서 해석

언어마다 `query.macro_f1`과 클래스별 건수를 확인하세요. 정답에 세 감성이 모두 있어야 세 클래스 Macro-F1을 계산합니다. 답변 지표에서는 대상·항목·근거의 출처와 위치, 감성이 모두 일치해야 한 건을 맞힌 것으로 셉니다. 언어별 전체 기록을 합산해 정밀도·재현율·F1을 계산합니다.

| 답변 평가 조건 | 모델에 제공하는 정보 | 읽는 방법 |
| --- | --- | --- |
| `inference` | 질문과 답변 원문 | 실제 추론의 전체 성능 |
| `gold_evidence` | 원문과 정답 근거 위치 | 일반 추론의 연결 문턱을 그대로 적용했을 때의 결과 |
| `gold_evidence_forced` | 원문과 정답 근거 위치 | 문턱을 넘는 연결이 없을 때에도 근거마다 하나를 강제 선택한 별도 진단 |
| `gold_links` | 원문과 정답 대상·항목·근거 연결 | 연결까지 알 때 감성을 얼마나 맞히는지 |

보고서에는 질문에만 대상명이 있는 표본의 기록 F1과 사실 설명에 평가를 잘못 붙인 답변 비율도 있습니다. 분모가 없으면 `null`을 반환합니다. 실제 사용 품질은 적용할 도메인에서 독립 검수한 보류 자료로 측정하세요. 체크포인트를 선정하는 개발 자료와 최종 비교에 사용할 평가 자료를 분리하면 같은 평가 자료에 맞춰 튜닝하는 일을 피할 수 있습니다.

언어별 `proposal_recall`에는 대상·항목·근거 각각의 정답 위치 수, 상위 12개 후보에 들어온 수, 점수 문턱까지 통과한 수와 두 재현율이 들어 있습니다. 한 답변 안의 같은 역할·위치는 한 번만 집계하고 빈 대상·항목은 제외합니다. 쿼리 전용 체크포인트도 같은 파일에서 질문을 채점하며 `answer`와 `proposal_recall`은 `null`을 반환합니다.

분할을 고정하기 전 다음 명령으로 그룹 ID, 정규화한 질문, 질문·답변 쌍의 중복을 검사할 수 있습니다. 출력에는 분할별 건수와 중복된 그룹 ID가 들어갑니다. 같은 문장을 번역하거나 바꿔 쓴 경우는 그룹 지정 단계에서 따로 확인하세요.

```bash
python examples/check_splits.py train=examples/train.jsonl dev=examples/eval.jsonl test=examples/test.jsonl
```

### 예제로 비교한 학습 옵션

세 파일은 직접 작성한 예시입니다. `train.jsonl`은 104행·16개 그룹, `eval.jsonl`은 개발용 32행·6개 그룹, `test.jsonl`은 최종 확인용 36행·6개 그룹입니다. 그룹과 입력 쌍은 분할 사이에 겹치지 않습니다. 비교에는 CPU, PyTorch 2.15.0, 24에포크, 시드 7·17·41을 사용했습니다. 질문 점수는 각 시드에서 네 언어 Macro-F1을 동일 가중치로 평균한 뒤 세 시드의 중앙값을 구했습니다.

| 학습 조건 | 개발 질문 점수 | 개발 한국어 질문 Macro-F1 | 개발 답변 정확 일치 F1 중앙값 |
| --- | ---: | ---: | ---: |
| 기존 52행, 기본 모델 | 0.394 | 0.281 | 0.000 |
| 대조 예제를 더한 104행, 기본 모델 | 0.588 | 0.886 | 0.000 |
| 104행, `--contrastive-links` | 0.538 | 0.622 | 0.000 |
| 104행, `--char-dropout 0.1` | 0.525 | 0.730 | 0.000 |
| 104행, `--hangul-jamo` | 0.597 | 0.822 | 0.000 |
| 104행, 문자 치환 0.1과 자모 결합 | 0.651 | 0.719 | 0.000 |

`--contrastive-links`는 정답과 대상·항목·근거 중 하나만 다른 오답 연결 사이의 점수 차이를 학습합니다. `--char-dropout`은 학습 중 일부 비공백 문자의 ID를 미등록 ID로 치환합니다. `--hangul-jamo`는 원문 한글 음절 한 위치에 초·중·종성 특징을 더합니다. 세 옵션은 각각 꺼진 상태가 기본입니다. Python에서도 같은 이름의 `train(..., contrastive_links=True, char_dropout=0.1, hangul_jamo=True)` 인자를 개별 지정할 수 있습니다. 기존 체크포인트는 그대로 로드됩니다.

기존 52행은 이 버전의 `examples/train.jsonl` 첫 52행입니다. 표를 재현하려면 해당 행을 별도 파일로 저장하고, 각 행의 학습 옵션으로 `senti-lens train`을 시드별로 실행한 뒤 `examples/eval.jsonl`을 채점합니다.

모든 조건과 시드에서 개발 답변 정답 24건 중 완전히 맞힌 기록은 0건이었습니다. 데이터 보강만 적용한 기본 모델은 시드 17에서 정답 대상 후보 16개 중 0개, 근거 후보 24개 중 2개를 점수 문턱 너머로 보냈습니다. 자모와 문자 치환을 결합한 조건에서 질문의 네 언어 평균 중앙값은 올랐지만 한국어 중앙값과 답변 점수까지 개선되지는 않았습니다. 이 결과에 따라 기본 학습 방식을 유지했습니다.

### 최종 예제와 공개 모델 비교

모델 선택이 끝난 뒤 104행으로 기본 학습한 시드 17 체크포인트를 사용했습니다. 언어당 질문 9건, 검수된 답변 6건, 정답 평가 표현 5건입니다. 다수 클래스 기준선은 해당 언어의 학습 질문에서 가장 빈번한 감성을 예측합니다. CardiffNLP XLM-T의 고정 INT8 모델과는 똑같은 원문 질문을 사용했습니다. [공개 모델과 고정 버전](https://huggingface.co/onnx-community/twitter-xlm-roberta-base-sentiment-ONNX/tree/3112e85dea04f0019bf01282916588e3c9dd9bc8)

| 언어 | 다수 클래스 질문 Macro-F1 | SentiLens 질문 Macro-F1 | Cardiff 질문 Macro-F1 | SentiLens 답변 정확 일치 |
| --- | ---: | ---: | ---: | ---: |
| 영어 | 0.238 | 0.859 | 0.741 | 0/5 |
| 한국어 | 0.238 | 0.556 | 0.896 | 0/5 |
| 아랍어 | 0.238 | 0.722 | 0.756 | 0/5 |
| 태국어 | 0.238 | 0.479 | 0.756 | 0/5 |

SentiLens가 최종 답변에서 출력한 기록은 1건이며 전체 정답 20건과 정확히 일치한 기록은 0건입니다. 정답 연결까지 제공한 조건에서는 감성 7/20건을 맞혔습니다. 데이터에 도메인별 실제 질문과 AI 답변을 추가하고 별도 검수 자료로 재측정해야 실사용 신뢰도를 추정할 수 있습니다.

```bash
senti-lens evaluate artifacts/sentiment.pt examples/test.jsonl > artifacts/final-report.json
python examples/compare_queries.py examples/train.jsonl examples/test.jsonl artifacts/sentiment.pt
```

공개 모델 비교는 선택 사항입니다. `python -m pip install onnxruntime tokenizers numpy`로 비교 도구를 설치합니다. 위 고정 버전의 `config.json`, `tokenizer.json`, `onnx/model_int8.onnx`를 디렉터리 구조대로 내려받고 같은 비교 명령 끝에 `--cardiff-dir /path/to/model`을 붙입니다. SentiLens의 학습과 추론은 이 의존성 없이 실행됩니다.

비교 명령에 `--long-input`을 더하면 SentiLens가 체크포인트의 문자 한도를 넘는 질문도 원문 전체로 분석합니다. 외부 모델도 함께 쓸 때에는 두 모델이 모두 질문 전체를 처리한 행에 대해서만 다수 클래스 기준선까지 함께 채점합니다. `coverage.total`과 `coverage.languages`에는 정답이 있는 질문 수, 실제 채점 수, 제외 수 및 처음 걸린 길이 한도가 표시됩니다. 고정 Cardiff 모델은 특수 토큰을 포함해 최대 512토큰을 받습니다.

## 모델의 적용 범위

쿼리 감성은 질문 원문 전체에서 판별합니다. 답변 추출기는 대상·항목·근거 각각에서 최대 12개의 양수 점수 후보를 뽑고, 후보 조합마다 평가 존재 여부와 감성을 예측합니다. 평가가 밀집한 답변에서는 일부 표현을 놓칠 수 있고, 한 표현에 여러 대상과 항목을 연결할 수도 있습니다.

기본 입력 한도는 질문과 답변을 합해 384 유니코드 코드 포인트입니다. 한도를 넘는 질문이나 답변은 Python에서 `long_input=True`, CLI에서 `--long-input`으로 추론하거나 평가할 수 있습니다. 기본 모드는 기존처럼 길이 오류를 반환합니다.

```python
long_answer = "제품 설명이 이어집니다. " * 40 + "가격은 비싸요."
result = analyzer.analyze("이 램프는 어때요?", long_answer, long_input=True, include_spans=True)
```

자신의 검수 파일을 `reviewed.jsonl`에 저장했다면 CLI에서도 같은 옵션으로 평가할 수 있습니다.

```bash
senti-lens evaluate artifacts/sentiment.pt reviewed.jsonl --long-input
```

체크포인트의 한도를 초과하고 `long_input=True`일 때 질문·답변 전체를 인코딩하고 구간 점수를 블록으로 나눠 계산합니다. 블록 한 변은 최대 `min(256, max_chars)`입니다. 체크포인트 한도 이내의 답변은 장문 옵션을 켜도 전체 구간 점수 행렬을 계산합니다. 블록 양쪽에 걸쳐 있는 표현과 멀리 떨어진 대상·근거도 후보가 됩니다. 반환된 위치는 항상 해당 질문 또는 답변 원문의 반열린 구간입니다. 점수 계산 시간은 여전히 길이의 제곱에 비례하고, 인코더 메모리는 입력 길이에 따라 증가합니다. 학습 시 길이 한도는 `--max-chars`로 설정하며 장문 추론 옵션은 학습에 적용되지 않습니다.

WildChat 개발 후보 120쌍 중 질문과 답변이 합쳐서 384자 이내인 쌍은 36개, 1,536자 이내는 95개이며 최장은 3,848자입니다. 긴 답변을 학습할 때는 학습 분할의 실제 길이를 기준으로 `--max-chars`를 정하세요.

학습에는 최소 한 개의 검수된 쿼리 라벨이 필요합니다. 검수된 답변이 전혀 없는 자료로 학습한 체크포인트는 쿼리 전용으로 사용할 수 있습니다. 질문 전용 체크포인트로 `analyze(query, answer)`에 비어 있지 않은 답변을 전달하면 `ValueError`가 발생합니다. 답변 평가까지 사용하려면 검수된 답변을 포함해 학습하세요. 기본 인코더는 처음 보는 문자를 공통 미등록 문자로 처리하므로 각 언어와 도메인의 표현이 학습 자료에 들어 있어야 합니다.

## 공개 데이터와 이용 조건

저장소에는 직접 작성한 예제와 공개 데이터의 재현 절차를 담았습니다. 외부 원문을 사용할 때는 각 자료 안내에 있는 명령으로 고정 버전을 복원하세요. 복원한 원문과 연구용 체크포인트는 로컬에서 관리합니다.

| 자료 | 규모 | 용도 |
| --- | ---: | --- |
| [WildChat 파일럿](data/wildchat-pilot/README.md) | 네 언어 각 20쌍 | 실제 사용자 질문·AI 답변. 이 중 언어별 5쌍은 두 검수자가 독립 주석할 수 있게 복원됩니다. |
| [WildChat 추가 개발 자료](data/wildchat-expansion/README.md) | 네 언어 각 10쌍 | 기존 파일럿과 대화 ID·정규화 질문이 다른 개발 후보입니다. |
| [WildChat 후속 검수 후보](data/wildchat-reserve/README.md) | 네 언어 각 5쌍 | 학습·개발·최종 분할을 아직 배정하지 않은 독립 검수 후보입니다. |
| [EmoWOZ DialMAGE](data/emowoz-query/README.md) | 영어 학습 180개·개발 464개 | 사람이 주석한 예약 대화로 질문자 감성을 평가합니다. 답변 추출 정답은 없습니다. |
| [TyDi QA](data/tydi-query-only/README.md) | 네 언어 각 10개 | 질문만 있는 입력 경로를 점검합니다. 감성 정답은 없습니다. |

## 개발 환경에서 검증하기

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

공개 모델 비교까지 검사하려면 같은 환경에 `python -m pip install onnxruntime tokenizers numpy`를 실행한 뒤 테스트를 다시 실행하세요.

모델은 [PyTorch 네트워크](src/senti_lens/model.py)에, 학습·체크포인트·추론은 [분석기](src/senti_lens/analyzer.py)에 있습니다. 데이터 형식이나 지표를 바꿀 때는 [주석 검증](src/senti_lens/data.py), [평가기](src/senti_lens/evaluation.py), [동작 명세](openspec/specs/sentiment-analysis/spec.md)를 함께 확인하세요. 버그 제보에는 재현 가능한 짧은 입력, 실행 명령, Python·PyTorch 버전, 기대 결과와 실제 결과를 담아 주세요. [GitHub 이슈](https://github.com/sunlee334/senti-lens/issues)

원문 구간, 모델 인덱스 변환, 공개 비교 모델의 토큰 한도는 [Lean 모델](lean/Model)에서도 확인할 수 있습니다. `lean/` 디렉터리에서 `lake build`로 증명을 재검사합니다.

## 라이선스

프로젝트 코드와 직접 작성한 예제는 MIT 라이선스로 제공합니다. 외부 자료는 각 데이터 디렉터리의 출처와 이용 조건을 따릅니다. [프로젝트 라이선스](LICENSE)
