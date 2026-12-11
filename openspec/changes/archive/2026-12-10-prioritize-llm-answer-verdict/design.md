## Context

호출자가 LLM에 보낸 질문과 받은 답변 원문을 전달한다. `Analyzer`는 이미 한 번의 분석으로 답변 작성자의 의견과 전체 판정을 계산한다. CLI는 이 라이브러리의 결과를 JSON으로 출력한다.

## Goals / Non-Goals

질문 대상에 대한 최종 평가와 해당 답변의 인용 근거를 기본 결과에서 확인할 수 있어야 한다. LLM 호출과 대화 이력 관리는 호출 애플리케이션이 맡는다.

## Decisions

- 기본 Python·CLI 분석과 검수 자료 평가는 `predict_answer_verdict`를 사용한다. 기본 출력에는 `answer_verdict`만 들어가며, 호출 중 질문의 극성을 계산하지 않는다. 여러 답변에는 같은 질문을 문맥으로 전달해 각각 판정한다. 답변 누락은 `unavailable`로 나타낸다.
- `include_details=True` 또는 `--details`를 명시하면 기존 통합 분석으로 진입한다. 이 방식이면 기본 결과에서 필드를 숨긴 뒤에도 질문 분류기가 실행되는 문제를 피할 수 있다.
- 입력 길이 정책은 기존 계약을 사용한다. 사용 예제는 긴 LLM 답변에 `long_input=True`를 사용한다.
- 작성자 본인의 찬반과 사실 설명을 기존 절 단위 판독 경로에서 처리한다. 판정의 증거를 찾을 수 없는 답변은 보류할 수 있다. 한국어 규칙이 바뀌므로 알고리즘 버전을 구분한다.

## Risks / Trade-offs

두 필드만 허용하는 호출자는 Python에서 `include_answer_verdict=False`, CLI에서 `--no-answer-verdict`를 지정해야 한다. 규칙의 적용 범위는 실제 자료와 대조 예시를 구별해 보고한다.
