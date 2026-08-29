"""Smoke tests for the Streamlit front-end using streamlit.testing.v1.AppTest.

The app is a single script (``app/Home.py``) with a top nav bar built from
native ``st.tabs()``: every tab's body executes on every rerun (Streamlit
tabs are a client-side show/hide over content that's always computed), so
all buttons across all tabs coexist in one ``AppTest`` run and must be
looked up by label rather than by page navigation.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_HOME = str(Path(__file__).resolve().parents[1] / "app" / "Home.py")


def _find_button(at: AppTest, label: str):
    for b in at.button:
        if b.label == label:
            return b
    raise AssertionError(f"button {label!r} not found; have {[b.label for b in at.button]}")


@pytest.fixture
def app():
    at = AppTest.from_file(APP_HOME, default_timeout=60)
    at.run()
    return at


def test_home_loads_without_exception(app):
    assert not app.exception
    assert any("XVA" in m.value for m in app.markdown)


def test_guarded_tabs_show_instructions_before_prerequisites(app):
    # Benchmark Curve / Simulation Settings / Results Dashboard all guard on
    # earlier steps; fresh state means none of their action buttons exist yet.
    labels = {b.label for b in app.button}
    assert "Build Curve" not in labels
    assert "Run Simulation" not in labels
    assert any("Bond Input" in e.value for e in app.error)


def test_bond_input_validates_with_default_values(app):
    _find_button(app, "Validate Bond").click().run()
    assert not app.exception
    assert app.session_state["bond_validated"] is True


def test_full_pipeline_flow_reaches_results_dashboard(app):
    _find_button(app, "Validate Bond").click().run()
    assert not app.exception

    _find_button(app, "Build Curve").click().run()
    assert not app.exception
    assert app.session_state["zero_curve"] is not None

    _find_button(app, "Run Simulation").click().run()
    assert not app.exception
    assert app.session_state["simulation_done"] is True

    # Results Dashboard KPI cards are rendered as raw HTML (st.markdown), not
    # st.metric, so check the underlying session-state values instead.
    xva_result = app.session_state["xva_result"]
    assert xva_result is not None
    assert xva_result.cva is not None
    assert xva_result.total_adjustment is not None
    assert app.session_state["mispricing_result"] is not None


def test_reset_button_clears_session_state(app):
    _find_button(app, "Validate Bond").click().run()
    assert app.session_state["bond_validated"] is True

    _find_button(app, "↺ Reset").click().run()
    assert not app.exception
    assert app.session_state["bond_validated"] is False
    assert app.session_state["zero_curve"] is None
