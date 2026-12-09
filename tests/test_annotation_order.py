import json

import pytest

from senti_lens import load_jsonl


def test_row_identity_ignores_order_but_retains_review_state(tmp_path):
    path = tmp_path / "ordered.jsonl"
    base = {"query": "OK?", "query_language": "en", "answer": "A good; B bad",
            "answer_language": "en", "group_id": "a"}
    records = [
        {"target": None, "aspect": None, "sentiment": label,
         "evidence": {"source": "answer", "start": start, "end": end}}
        for label, start, end in [("positive", 2, 6), ("negative", 10, 13)]
    ]
    path.write_text("\n".join(json.dumps(dict(base, answer_evaluations=r))
                              for r in [records, records[::-1]]), encoding="utf-8")
    with pytest.raises(ValueError, match=":2: duplicate example"):
        load_jsonl(path)
    path.write_text(json.dumps(base) + "\n" + json.dumps(dict(base, answer_evaluations=[])),
                    encoding="utf-8")
    assert [row.evaluations for row in load_jsonl(path)] == [()]
