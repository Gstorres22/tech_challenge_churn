"""Testes do limiar de decisão usado pela API (churn.config.load_threshold)."""

import json

import pytest

from churn.config import DEFAULT_THRESHOLD, METRICS_PATH, load_threshold


def _write_metrics(tmp_path, payload) -> str:
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_threshold_is_read_from_metrics_json(tmp_path, monkeypatch):
    monkeypatch.delenv("CHURN_THRESHOLD", raising=False)
    path = _write_metrics(tmp_path, {"threshold": 0.23})

    assert load_threshold(path) == pytest.approx(0.23)


def test_env_var_overrides_metrics_json(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_THRESHOLD", "0.4")
    path = _write_metrics(tmp_path, {"threshold": 0.23})

    assert load_threshold(path) == pytest.approx(0.4)


def test_empty_env_var_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_THRESHOLD", "")
    path = _write_metrics(tmp_path, {"threshold": 0.23})

    assert load_threshold(path) == pytest.approx(0.23)


def test_falls_back_to_default_when_metrics_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("CHURN_THRESHOLD", raising=False)

    assert load_threshold(tmp_path / "nao_existe.json") == DEFAULT_THRESHOLD


def test_falls_back_to_default_when_field_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("CHURN_THRESHOLD", raising=False)
    path = _write_metrics(tmp_path, {"roc_auc": 0.84})

    assert load_threshold(path) == DEFAULT_THRESHOLD


@pytest.mark.parametrize("value", ["0", "1", "1.5", "-0.1"])
def test_invalid_threshold_raises(monkeypatch, value):
    monkeypatch.setenv("CHURN_THRESHOLD", value)

    with pytest.raises(ValueError):
        load_threshold()


def test_versioned_metrics_threshold_matches_champion(monkeypatch):
    """O limiar servido pela API deve ser o mesmo do modelo campeão versionado."""
    monkeypatch.delenv("CHURN_THRESHOLD", raising=False)
    if not METRICS_PATH.exists():
        pytest.skip("models/metrics.json não encontrado; rode o treino primeiro.")

    expected = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["threshold"]

    assert load_threshold(METRICS_PATH) == pytest.approx(expected)
    assert load_threshold(METRICS_PATH) != DEFAULT_THRESHOLD
