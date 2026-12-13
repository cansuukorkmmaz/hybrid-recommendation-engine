from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybridrec.cli import build_parser, main


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)  # isolate relative default paths
    return tmp_path


def test_full_workflow(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = workspace / "data"
    model = workspace / "model.joblib"
    assert main(["generate-data", "--out", str(data), "--users", "60", "--items", "40"]) == 0
    assert (data / "items.csv").is_file() and (data / "interactions.csv").is_file()

    assert main(["train", "--data", str(data), "--out", str(model)]) == 0
    assert model.is_file()

    capsys.readouterr()
    assert (
        main(
            [
                "recommend",
                "--model",
                str(model),
                "--user",
                "u00001",
                "-k",
                "3",
                "--json",
                "--log-level",
                "WARNING",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "strategy=personalized" in out
    payload = json.loads(out[out.index("\n[\n") + 1 :])
    assert len(payload) == 3

    reports = workspace / "reports"
    assert (
        main(["benchmark", "--data", str(data), "--out", str(reports), "--no-tune", "-k", "5"]) == 0
    )
    assert (reports / "benchmark.md").is_file()


def test_custom_config(workspace: Path) -> None:
    data = workspace / "data"
    cfg = workspace / "cfg.toml"
    cfg.write_text("[hybrid]\nweights = { content = 1.0 }\n", encoding="utf-8")
    main(["generate-data", "--out", str(data), "--users", "30", "--items", "20"])
    assert (
        main(
            [
                "train",
                "--data",
                str(data),
                "--config",
                str(cfg),
                "--out",
                str(workspace / "m.joblib"),
            ]
        )
        == 0
    )


def test_missing_data_returns_error_code(workspace: Path) -> None:
    assert main(["train", "--data", str(workspace / "nothing")]) == 1


def test_serve_invokes_uvicorn(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}

    def fake_run(app: str, **kwargs: object) -> None:
        calls["app"] = app
        calls.update(kwargs)

    monkeypatch.setattr("uvicorn.run", fake_run)
    monkeypatch.delenv("HYBRIDREC_MODEL_PATH", raising=False)
    assert main(["serve", "--port", "9001", "--model", "x.joblib"]) == 0
    assert calls["app"] == "hybridrec.api.app:create_app" and calls["port"] == 9001
    import os

    assert os.environ["HYBRIDREC_MODEL_PATH"] == "x.joblib"
    monkeypatch.delenv("HYBRIDREC_MODEL_PATH")


def test_parser_requires_command() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([])
