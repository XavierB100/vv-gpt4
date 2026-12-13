import json
import math
import socket
import sys

import pytest

from vvgpt import benchmark


def test_offline_pair_uses_same_holdout_and_no_studio(tmp_path, monkeypatch, capsys):
    def offline(*args):
        pytest.fail("Offline benchmark tried to connect")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "empty"))
    monkeypatch.setenv("VVGPT_DATA", str(tmp_path / "studio"))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--steps", "2"])
    benchmark.main()
    report = json.loads(capsys.readouterr().out)
    assert not (tmp_path / "studio").exists()
    classic, revised = report["runs"]
    assert classic["config"].pop("architecture") == "classic"
    assert revised["config"].pop("architecture") == "revised"
    assert classic["config"] == revised["config"]
    for run in report["runs"]:
        summary = run["summary"]
        assert summary["device"] == "cpu"
        assert [row["step"] for row in run["curve"]] == [1, 2]
        assert summary["best_step"] == min(run["curve"], key=lambda row: row["val"])["step"]
        assert math.isfinite(summary["test"]["bits_per_byte"])
    a, b = (run["summary"]["test"] for run in report["runs"])
    assert a["text_sha256"] == b["text_sha256"]
    assert report["revised_minus_classic_bpb"] == b["bits_per_byte"] - a["bits_per_byte"]


@pytest.mark.parametrize("args", [["--steps", "1"], ["--seed", "-1"], ["--steps", "5001"]])
def test_invalid_budget(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["benchmark", *args])
    with pytest.raises(SystemExit, match="2"):
        benchmark.main()


def test_output_is_exclusive_and_failed_run_leaves_no_report(monkeypatch, tmp_path):
    corpus = tmp_path / "short.txt"
    corpus.write_text("A few words. " * 50)
    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["benchmark", "--text", str(corpus), "--output", str(output)])
    with pytest.raises(SystemExit, match="2"):
        benchmark.main()
    assert not output.exists()
    output.write_text("keep")
    with pytest.raises(SystemExit, match="2"):
        benchmark.main()
    assert output.read_text() == "keep"


def test_html_report_contains_real_metrics_and_escapes_metadata():
    report = json.loads((benchmark.EXAMPLE.parent / "benchmark.json").read_text())
    report["machine"] = "<script>bad()</script>"
    html = benchmark.render_report(report)
    assert "<script>" not in html
    assert html.count("<polyline") == 4
    for run in report["runs"]:
        assert f'{run["summary"]["test"]["bits_per_byte"]:.4f}' in html
        assert run["summary"]["test"]["text_sha256"] in html
