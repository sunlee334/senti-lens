# AI 답변 없이 입력하는 네 언어 질문

TyDi QA의 `primary_task` 검증 분할에서 영어·한국어·아랍어·태국어 질문을 각각 10개씩 골랐습니다. 참여자가 답을 모르는 질문을 해당 언어로 직접 작성했고, 원본의 답은 위키백과 문서에서 찾도록 설계됐습니다. 이 자료는 AI 답변을 수집하지 않았습니다. SentiLens에는 질문만 입력하며 서비스의 실제 응답 누락률은 별도로 측정해야 합니다. [원본 프로젝트](https://github.com/google-research-datasets/tydiqa) · [Clark 외, 2020](https://aclanthology.org/2020.tacl-1.30/)

원문 40개는 `local/questions.jsonl`에 있습니다. 지리·문화·언어·스포츠 등 일반 지식 질문 중 서로 다른 문서에서 하나씩 골랐습니다. 각 질문의 철자와 공백은 그대로 두고, 원본 문서 URL의 SHA-256으로 `group_id`를 만들었습니다. `query_sentiment`는 미주석 상태이며 감성별 빈도와 정확도는 알 수 없습니다.

| 언어 | 질문 수 | 질문 길이 범위 (유니코드 코드 포인트) |
| --- | ---: | ---: |
| 영어 | 10 | 34~87 |
| 한국어 | 10 | 13~34 |
| 아랍어 | 10 | 20~41 |
| 태국어 | 10 | 25~73 |

## 검증과 복원

예제 세 분할 및 WildChat 파일럿과 NFKC·대소문자·공백을 정규화한 질문 중복은 0건이었습니다. 104행 예제로 학습한 기본 모델(시드 17)에 40개 질문을 `Analyzer.analyze(query)`로 각각 입력했을 때 모두 세 감성 중 하나와 `answer_evaluations=None`을 반환했습니다.

새 체크아웃에서 다음 명령을 실행하면 원본을 내려받아 체크섬을 검사하고 JSONL 파일을 만듭니다. 이미 원본 Parquet가 있다면 `--source 경로`를 추가하세요. 다른 파일에 복원하려면 `--output 경로`를 지정하세요.

```bash
uv run data/tydi-query-only/restore.py
```

원본은 2026년 12월 9일 확인한 리비전 `da78f23f9119363459acbaf46bf89426ff26c259`입니다. 데이터 카드의 라이선스 표기는 Apache-2.0입니다. 로컬 원문은 Git에서 제외하고, 복원에 필요한 파일 주소·행 번호·체크섬을 보관합니다. [고정 데이터 카드](https://huggingface.co/datasets/google-research-datasets/tydiqa/blob/da78f23f9119363459acbaf46bf89426ff26c259/README.md) · [추출 목록](manifest.json)
