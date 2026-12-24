import ast
import tomllib
from pathlib import Path

import demo_logic
import numpy as np
import pytest
import streamlit as st
from demo_logic import (
    ALLOWED_EPSILONS,
    ASSETS,
    RECORD_IDS,
    InvalidInputError,
    compute_record_fraud_score,
    get_attack_confidence,
    load_demo_assets,
    validate_epsilon,
    validate_record_id,
)
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"


def start_demo_app() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=60).run()


def assert_app_rendered_cleanly(at: AppTest) -> None:
    assert not at.exception
    assert not at.error
    assert len(at.tabs) == 3


def test_assets_load_and_are_balanced() -> None:
    a = load_demo_assets()
    assert set(a.models) == set(ALLOWED_EPSILONS)
    assert a.is_fraud.sum() == 100
    assert a.is_member.sum() == 100
    assert (a.is_fraud & a.is_member).sum() == 50
    assert sum(p.stat().st_size for p in ASSETS.rglob("*") if p.is_file()) < 20 * 1024 * 1024
    for e in ALLOWED_EPSILONS:
        s = [compute_record_fraud_score(a, r, e) for r in RECORD_IDS]
        assert np.isfinite(s).all()
        assert all(0 <= v <= 1 for v in s)
        assert all(0 <= get_attack_confidence(a, r, e) <= 1 for r in RECORD_IDS)


@pytest.mark.parametrize("e", ALLOWED_EPSILONS)
def test_every_record_renders_at_every_epsilon(e: str) -> None:
    a = load_demo_assets()
    at = start_demo_app()
    at.select_slider(key="epsilon").set_value(e)
    for r in RECORD_IDS:
        at.selectbox(key="record_id").set_value(r).run()
        assert_app_rendered_cleanly(at)
        assert at.selectbox(key="record_id").value == r
        assert at.select_slider(key="epsilon").value == e
        assert at.metric[0].value == f"{compute_record_fraud_score(a, r, 'inf'):.1%}"


def test_answer_is_hidden_until_revealed_and_resets_on_new_record() -> None:
    a = load_demo_assets()
    at = start_demo_app()
    assert not at.info
    at.button[0].click().run()
    assert ("**was**" in at.info[0].value) == bool(a.is_member[0])
    at.selectbox(key="record_id").set_value(2).run()
    assert not at.info


@pytest.mark.parametrize("v", [0, 201, -1, 1.0, "1", True, None, "../secret"])
def test_invalid_record_is_rejected(v: object) -> None:
    with pytest.raises(InvalidInputError):
        validate_record_id(v)


@pytest.mark.parametrize("v", ["2", "10", 5, float("inf"), "", None, "../inf"])
def test_invalid_epsilon_is_rejected(v: object) -> None:
    with pytest.raises(InvalidInputError):
        validate_epsilon(v)


@pytest.mark.parametrize(("k", "v"), [("record_id", 999), ("epsilon", "../inf")])
def test_tampered_widget_state_never_renders_or_leaks(k: str, v: object) -> None:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state[k] = v
    at.run()
    assert not at.exception
    assert at.error or at.session_state[k] != v
    for e in at.error:
        assert str(v) not in e.value


def test_internal_error_shows_generic_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_with_private_detail() -> None:
        raise RuntimeError("private path D:/secret")

    st.cache_resource.clear()
    monkeypatch.setattr(demo_logic, "load_demo_assets", fail_with_private_detail)
    at = start_demo_app()
    st.cache_resource.clear()
    assert not at.exception
    assert [e.value for e in at.error] == ["Something went wrong. Please reload the page."]


def test_app_has_no_upload_or_text_input_and_hides_tracebacks() -> None:
    t = ast.parse(APP.read_text(encoding="utf-8"))
    c = {n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute)}
    assert not c & {"file_uploader", "text_input", "text_area", "chat_input", "query_params"}
    f = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert f["client"]["showErrorDetails"] == "none"
