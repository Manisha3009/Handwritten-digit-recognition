"""Open every page the way Streamlit does and check that nothing crashes."""

import pytest
from streamlit.testing.v1 import AppTest

from src.utils.helpers import CHECKER_PATH, PROJECT_ROOT

APP = PROJECT_ROOT / "app"
# The Dataset Explorer is left out because it may need to download MNIST.
PAGES = [
    "Home.py",
    "pages/1_Digit_Recognition.py",
    "pages/2_Upload_Image.py",
    "pages/3_Model_Performance.py",
    "pages/5_Prediction_History.py",
    "pages/6_About_Project.py",
]


def open_page(page):
    app = AppTest.from_file(str(APP / "Home.py"), default_timeout=60).run()
    return app if page == "Home.py" else app.switch_page(page).run()


def click(app, label):
    return next(button for button in app.button if button.label == label).click().run()


@pytest.mark.parametrize("page", PAGES)
def test_page_opens_without_errors(page):
    app = open_page(page)
    assert not app.exception
    assert not app.error


def test_predicting_an_empty_canvas_shows_a_hint():
    app = click(open_page("pages/1_Digit_Recognition.py"), "Predict")
    assert "canvas is empty" in app.warning[0].value


@pytest.mark.skipif(not CHECKER_PATH.is_file(), reason="Train the model first")
def test_sample_prediction_reaches_the_history_and_can_be_cleared():
    app = open_page("pages/2_Upload_Image.py")
    app.selectbox[0].select("mnist_42_dark_on_light.png").run()
    app = click(app, "Predict number")
    assert not app.exception
    history = app.session_state["prediction_history"]
    assert [entry["number"] for entry in history] == ["42"]

    app = click(app.switch_page("pages/5_Prediction_History.py").run(), "Clear all")
    assert app.session_state["prediction_history"] == []


def test_both_themes_match_the_streamlit_settings():
    """Our colours and Streamlit's own must change together."""
    import tomllib

    from app.components.theme import DARK, LIGHT

    settings = tomllib.loads((PROJECT_ROOT / ".streamlit/config.toml").read_text("utf-8"))
    for name, palette in (("light", LIGHT), ("dark", DARK)):
        assert settings["theme"][name]["textColor"] == palette.ink
        assert settings["theme"][name]["borderColor"] == palette.line
