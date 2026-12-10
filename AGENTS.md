# SentiLens 개발

- 학습·추론·체크포인트는 `src/senti_lens/analyzer.py`에 있습니다. 모델은 `model.py`와 `verdict.py`, JSONL 검증은 `data.py`, 지표는 `evaluation.py`, 명령 진입점은 `cli.py`에 있습니다.
- 개발 환경은 `python -m pip install -e '.[test]'`로 설치합니다. `python -m pytest -q`로 테스트를 실행합니다.
- `examples/`에 UTF-8 JSONL 학습·평가 예제가 있습니다. `senti-lens train examples/verdict-train.jsonl artifacts/answer-verdict.pt --epochs 24 --max-chars 192 --hangul-jamo --seed 17`로 전체 판정을 학습하고 `senti-lens evaluate artifacts/answer-verdict.pt examples/verdict-test.jsonl --long-input`으로 평가합니다.
- 공개 데이터의 고정 버전 복원과 이용 조건은 `data/` 아래 각 README에 있습니다. 복원한 원문과 체크포인트는 로컬에서 관리합니다.
- 실제 한국어 답변 쌍을 포함한 학습·개발·평가 명령은 `data/helpsteer3-verdict/README.md`에 있습니다.
