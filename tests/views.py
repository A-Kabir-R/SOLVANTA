"""Helpers that open a view of the real application without a browser."""
from conftest import ROOT
from streamlit.testing.v1 import AppTest

SECTIONS = ("Best designs", "Distribution", "Influence", "Response", "Interactions", "Materials", "Reliability", "Downloads")


def widget(kind, key):
    return next(w for w in kind if w.key == key)


def words(a):
    return " ".join(str(getattr(e, "body", "")) + str(getattr(e, "value", "")) for e in a.main)


def click(a, key):
    widget(a.button, key).click()
    a.run()
    assert not a.exception, [e.message for e in a.exception]
    return a


def opened(run=None, view="results"):
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
    a.session_state["view"] = view
    if run is not None:
        a.session_state["run"] = run
    a.run()
    assert not a.exception, [e.message for e in a.exception]
    return a
