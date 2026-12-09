# WildChat 독립 검수 후보 20쌍

영어·한국어·아랍어·태국어에서 서로 다른 대화의 첫 사용자 질문과 첫 AI 답변을 5쌍씩 확보했습니다. 각 행에는 대화 ID, 두 발화의 언어, 질문·답변 원문이 있습니다. 주석과 분할은 아직 정하지 않았으며 모델 학습·추론·성능 측정에 사용하지 않았습니다. 원문은 Git에서 제외하는 `local/conversations.jsonl`에 복원합니다.

## 출처와 선정

2026년 12월 9일 Allen Institute for AI의 WildChat-1M 고정 리비전에서 조사했습니다. 먼저 기존 파일럿·추가 개발 표본에 쓰인 적이 없는 11번과 12번 파일을 확인했습니다. 두 파일에서 대화와 첫 두 발화가 모두 태국어로 표시된 행은 필터 적용 전에도 3건이었습니다. 나머지 파일의 번호순으로 0번을 추가해 네 언어 할당량을 채웠습니다. 세 파일의 179,567행을 전체 선정 모집단으로 삼았습니다. [고정 원본 파일 목록](https://huggingface.co/datasets/allenai/WildChat-1M/tree/f12f35c1a0a6084770f68fa40a6167d36b1984e1/data)

| 언어 | 기존 자료와 대조한 뒤 남은 후보 행 | 선정된 대화 |
| --- | ---: | ---: |
| 영어 | 95,483 | 5 |
| 한국어 | 815 | 5 |
| 아랍어 | 959 | 5 |
| 태국어 | 13 | 5 |

후보 수는 후보들 사이의 중복을 제거하기 전의 수입니다. 선정 절차는 다음과 같습니다.

1. 대화와 첫 두 발화에서 `toxic`, `redacted`가 모두 `false`이고 세 언어 태그가 일치하는 행을 골랐습니다. 첫 두 역할이 `user`, `assistant` 순서이며 두 원문 모두 공백을 제외한 문자가 있어야 합니다. 원본 대화 해시와 두 발화 ID도 확인했습니다.
2. NFKC로 정규화한 각 원문에서 URL, 연락처·숫자열, 비밀번호 등 명시된 패턴을 대소문자 구분 없이 검사해 일치하는 쌍을 제외했습니다. 원문에 탭·줄바꿈·캐리지 리턴 이외의 유니코드 제어 문자가 있는 쌍도 제외했습니다. 정확한 정규식은 `manifest.json`의 `selection.excluded_pattern_python_re_ignorecase`에 있습니다.
3. 프로젝트 예제, 기존 WildChat 120쌍, TyDi QA 및 EmoWOZ를 포함한 976행과 대조했습니다. 기존 그룹 ID, 두 WildChat 매니페스트의 발화 ID, 정규화된 질문 또는 질문·답변 쌍이 같은 행을 제외했습니다. 텍스트는 NFKC → `casefold()` → 연속 공백을 한 칸으로 합치고 양끝 공백을 제거하는 순서로 비교했습니다.
4. 후보를 `SHA-256(UTF-8("sentilens-wildchat-reserve-v1/" + conversation_hash))` 오름차순으로 정렬했습니다. 동률은 원본 파일명과 0부터 시작하는 행 번호로 정했습니다. 순서대로 현재 묶음 안에서도 위 중복 규칙을 적용하면서 언어별 첫 5쌍을 채택했습니다. 주제·길이·감성에 따른 선별이나 원문 열람은 수행하지 않았습니다.

WildChat 언어 태그는 자동 판정입니다. 연락처 패턴은 일부 개인정보만 검출합니다. 변형·번역의 의미 중복은 검증하지 않았습니다. 이 소규모 표본의 대상 서비스 대표성과 언어별 성능은 아직 알 수 없습니다.

## 복원 및 검증

저장소 루트에서 아래 명령을 실행하면 새 디렉터리에 같은 20쌍을 복원할 수 있습니다. 원본 파일을 이미 보유한 경우 `--shard-dir 경로`를 덧붙입니다.

```bash
uv run data/wildchat-pilot/restore.py data/wildchat-reserve/local --manifest data/wildchat-reserve/manifest.json
```

고정 원본에서 내려받은 세 파일의 SHA-256을 Hugging Face LFS 메타데이터와 대조했습니다. 기존 복원기로 오프라인 추출한 JSONL은 독립적으로 추출한 60,363바이트와 일치했습니다. 파일 해시는 `a9f22dc037cca008deddb07624d7bd3e1776d1c3840fb12966326cbaa348f193`입니다. 언어, 모델명, 0부터 시작하는 행 번호, 그룹 ID, 두 발화 ID, 질문·답변 각각의 UTF-8 해시와 대조 자료 목록을 기록했습니다. [추출 매니페스트](manifest.json)

Allen Institute for AI는 WildChat 데이터베이스에 ODC-By 1.0을 적용합니다. 개별 발화에는 별도의 권리가 있을 수 있습니다. [데이터 카드](https://huggingface.co/datasets/allenai/WildChat-1M) · [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)
