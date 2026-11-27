import builtins
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def fit_modal_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", MagicMock())
    spec = importlib.util.spec_from_file_location(
        "fit_modal_under_test", ROOT / "scripts" / "fit_modal.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_modal_gpu(monkeypatch, fit_modal_module):
    monkeypatch.setattr(fit_modal_module, "GPU", "cpu")
    assert fit_modal_module.modal_gpu() is None
    monkeypatch.setattr(fit_modal_module, "GPU", "L4")
    assert fit_modal_module.modal_gpu() == "L4"


def test_recommended_precision(fit_modal_module):
    assert fit_modal_module.recommended_precision("T4") == "16-mixed"
    assert fit_modal_module.recommended_precision("L4") == "bf16-mixed"
    assert fit_modal_module.recommended_precision("H100") == "bf16-mixed"
    assert fit_modal_module.recommended_precision("CPU") is None
    assert fit_modal_module.recommended_precision(None) is None


def test_with_precision_override(fit_modal_module):
    overrides = (
        "experiment=ijepa_rescaled",
        "trainer.precision=16-mixed",
        "++trainer.precision=16-mixed",
        "trainer.max_epochs=6",
    )
    result = fit_modal_module.with_precision_override(overrides, "bf16-mixed")
    assert result == (
        "experiment=ijepa_rescaled",
        "trainer.max_epochs=6",
        "trainer.precision=bf16-mixed",
    )


def test_configured_precision_from_experiment(fit_modal_module):
    overrides = ("experiment=ijepa_rescaled", "trainer.max_epochs=6")
    assert fit_modal_module.configured_precision(overrides) == "16-mixed"


def test_with_modal_overrides(fit_modal_module):
    overrides = ("experiment=ijepa_rescaled", "trainer.max_epochs=6")

    assert fit_modal_module.with_modal_overrides(overrides) == (
        "callbacks=modal",
        "trainer=modal",
        "experiment=ijepa_rescaled",
        "trainer.max_epochs=6",
    )


def test_apply_precision_recommendation_skips_matching_precision(monkeypatch, fit_modal_module):
    monkeypatch.setattr(fit_modal_module, "configured_precision", lambda overrides: "bf16-mixed")
    monkeypatch.setattr(
        fit_modal_module,
        "confirm_precision_change",
        lambda *args: pytest.fail("prompt should not run"),
    )
    overrides = ("experiment=ijepa_rescaled",)
    assert fit_modal_module.apply_precision_recommendation(overrides, "L4") == overrides


def test_apply_precision_recommendation_accepts_default(monkeypatch, fit_modal_module):
    monkeypatch.setattr(fit_modal_module, "configured_precision", lambda overrides: "16-mixed")
    monkeypatch.setattr(builtins, "input", lambda prompt="": "")
    overrides = ("experiment=ijepa_rescaled", "trainer.max_epochs=6")
    result = fit_modal_module.apply_precision_recommendation(overrides, "L4")
    assert result == (
        "experiment=ijepa_rescaled",
        "trainer.max_epochs=6",
        "trainer.precision=bf16-mixed",
    )


def test_apply_precision_recommendation_keeps_requested_on_no(monkeypatch, fit_modal_module):
    monkeypatch.setattr(fit_modal_module, "configured_precision", lambda overrides: "16-mixed")
    monkeypatch.setattr(builtins, "input", lambda prompt="": "n")
    overrides = ("experiment=ijepa_rescaled", "trainer.max_epochs=6")
    assert fit_modal_module.apply_precision_recommendation(overrides, "L4") == overrides
