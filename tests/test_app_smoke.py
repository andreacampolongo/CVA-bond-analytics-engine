"""Smoke tests for the Streamlit front-end using streamlit.testing.v1.AppTest.

Pages must be reached via ``switch_page`` from the ``Home`` entry point (not
loaded standalone with ``AppTest.from_file("app/pages/...")``): Streamlit's
page-link registry is only populated when navigation starts from the app's
main script, matching how a real user reaches these pages via
``streamlit run app/Home.py``.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_HOME = str(Path(__file__).resolve().parents[1] / "app" / "Home.py")


@pytest.fixture
def app():
    at = AppTest.from_file(APP_HOME, default_timeout=60)
    at.run()
    return at


def test_home_page_loads_without_exception(app):
    assert not app.exception
    assert app.title[0].value == "CVA Bond Analytics Engine"


def test_bond_input_guard_free_and_validates(app):
    app.switch_page("pages/1_Bond_Input.py")
    app.run()
    assert not app.exception

    app.button[0].click().run()  # "Validate Bond" with default field values
    assert not app.exception
    assert app.session_state["bond_validated"] is True


def test_benchmark_curve_shows_guard_when_bond_not_validated():
    at = AppTest.from_file(APP_HOME, default_timeout=60)
    at.run()
    at.switch_page("pages/2_Benchmark_Curve.py")
    at.run()
    assert not at.exception
    assert any("Bond Input" in e.value for e in at.error)


def test_full_pipeline_flow_reaches_results_dashboard(app):
    app.switch_page("pages/1_Bond_Input.py")
    app.run()
    app.button[0].click().run()  # Validate Bond
    assert not app.exception

    app.switch_page("pages/2_Benchmark_Curve.py")
    app.run()
    app.button[0].click().run()  # Build Curve (risk-free, default radio option)
    assert not app.exception
    assert app.session_state["zero_curve"] is not None

    app.switch_page("pages/3_Simulation_Settings.py")
    app.run()
    app.button[0].click().run()  # Run Simulation
    assert not app.exception
    assert app.session_state["simulation_done"] is True

    app.switch_page("pages/4_Results_Dashboard.py")
    app.run()
    assert not app.exception
    metric_labels = {m.label for m in app.metric}
    assert {"Fair value (no CVA)", "Fair value (with CVA)", "Market price", "Total CVA"} <= metric_labels
