import os

import pytest
import torch

from senti_lens import cli


@pytest.mark.parametrize("alias", ["same", "relative", "absolute", "symbolic", "hard"])
def test_cli_rejects_input_as_checkpoint_before_reading(tmp_path, monkeypatch, capsys, alias):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "train.jsonl"
    original = b'{"query": "private example"}\n'
    source.write_bytes(original)
    destination = {"same": "train.jsonl", "relative": "./train.jsonl",
                   "absolute": str(source)}.get(alias, "alias.pt")
    if alias == "symbolic":
        os.symlink(source, destination)
    if alias == "hard":
        os.link(source, destination)
    monkeypatch.setattr(cli, "load_jsonl", lambda path: pytest.fail("data was read"))
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["train", "train.jsonl", destination])
    assert exit_info.value.code == 2
    assert "different files" in capsys.readouterr().err
    assert source.read_bytes() == original


@pytest.mark.parametrize("contents", ["empty", "truncated", "jsonl"])
def test_cli_reports_unreadable_checkpoint_without_a_traceback(tmp_path, capsys, contents):
    checkpoint = tmp_path / "model.pt"
    if contents == "truncated":
        torch.save({"format": 1}, checkpoint)
        checkpoint.write_bytes(checkpoint.read_bytes()[:64])
    else:
        checkpoint.write_bytes(b"" if contents == "empty" else b'{"query":"hello"}\n')

    with pytest.raises(SystemExit) as error:
        cli.main(["analyze", str(checkpoint), "Hello?"])
    output = capsys.readouterr()
    assert error.value.code == 2
    assert output.out == ""
    assert str(checkpoint) in output.err
    assert "Traceback" not in output.err
