from __future__ import annotations

from streamlit.testing.v1 import AppTest

from conftest import PROJECT_ROOT


def test_streamlit_dynamite_bts_top_5_smoke():
    app = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py"))
    app.run(timeout=60)
    assert not app.exception

    app.text_input[0].input("Dynamite")
    app.slider[0].set_value(5)
    app.run(timeout=60)
    assert not app.exception

    bts_option = next(
        option
        for option in app.selectbox[0].options
        if "BTS" in str(option)
    )
    app.selectbox[0].select(bts_option)
    app.run(timeout=60)
    assert not app.exception

    app.button[0].click()
    app.run(timeout=60)
    assert not app.exception
    assert any("Top 5 audio neighbors" in item.value for item in app.subheader)
