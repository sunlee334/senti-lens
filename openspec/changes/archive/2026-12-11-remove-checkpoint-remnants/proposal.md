## Why

판정기가 항상 제공되는 현재에도 평가 결과에는 과거의 선택적 모델 탑재 여부가 남아 있다. 이전 학습 자료 분리에서 사용한 해시 함수는 한 복원 도구에서만 쓴다.

## What Changes

- 검수 보고서에서 선택적 체크포인트의 지원 표시를 제거한다.
- 공개 답변 복원에 필요한 질문 해시 계산은 해당 스크립트에서 수행한다. 모든 판정과 검수 지표, 공개 자료의 관측 ID는 유지한다.

## Capabilities

### Modified Capabilities

- `sentiment-analysis` — 현행 평가 보고서 계약을 명시한다.

## Impact

이전 평가 결과의 `answer_verdict.supported` 필드를 읽던 호출자는 해당 확인을 제거해야 한다. 질문과 답변을 판정하는 Python 및 CLI 인터페이스는 유지한다.
