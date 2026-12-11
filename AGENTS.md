# SentiLens 개발

- 분석은 현재 질문과 답변에 대한 결정적 언어 규칙으로 수행합니다. 예제와 외부 JSONL은 평가 자료입니다. 추론 경로에서 파일, 모델 가중치, 네트워크 또는 이전 호출 기록을 참조하지 않습니다.
- 공개 API와 길이·상태 처리는 `src/senti_lens/analyzer.py`, 발화 목적과 작성자 구분은 `reply_purpose.py`, 선택·배제 의향은 `choice.py`, 대상·정정·근거 판정은 `rules.py`, JSONL 검증은 `data.py`, 평가 지표는 `evaluation.py`에 있습니다.
- 개발 환경은 `python -m pip install -e '.[test]'`로 설치합니다. 전체 검증은 `python -m pytest -q`로 수행합니다.
- 저장소 루트에서 `senti-lens analyze 'A는 어떤가요?' --answer 'A를 추천합니다.'`로 분석하고, `senti-lens evaluate examples/verdict-test.jsonl --long-input`으로 평가합니다.
- 근거는 원문 기준 유니코드 코드 포인트의 반열린 구간입니다. 대상·용도를 바꾼 대조 사례, 인용·부정·조건·장문과 데이터 없는 설치를 함께 점검합니다.
- README는 영문으로 작성합니다. 공개 자료의 복원·출처·이용 조건은 `data/` 아래 각 README에 있습니다.
