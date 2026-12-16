"""AppTest: Standard, jeder Button, jeder Regler an Minimum und Maximum, alle Regler zugleich, jede Instanz, jedes Verfahren, Permalink."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import bbu_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app(**params) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    for key, value in params.items():
        at.query_params[key] = str(value)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _ok(at, label=""):
    assert not at.exception, (label, [str(e) for e in at.exception])


def test_app_laedt_und_zeigt_alle_abschnitte():
    at = _fresh_app()
    texte = [m.value for m in at.markdown]
    for u in ("## 1️⃣ Ertrag je Ziehung gegen Ertrag je Verbrauch", "## 2️⃣ Ein Lauf", f"## 3️⃣ {C.TABLE_RUNS} feste Läufe"):
        assert any(t.startswith(u) for t in texte), u
    assert [s.value for s in at.subheader][:3] == ["🔬 Wie viel hängt an der Breite?", "🔬 Erst erkunden, dann festlegen", "🔬 Die Kappung in S1"]
    assert len(at.metric) == 4 and len(at.dataframe) >= 6


def test_jeder_button_ohne_fehler():
    at = _fresh_app()
    labels = [b.label for b in at.button]
    assert labels
    for index, label in enumerate(labels):
        at.button[index].click().run()
        _ok(at, label)


@pytest.mark.parametrize("key,values", [("inst_select", ["F2", "S1"]), ("budget_slider", [100, 10000]), ("width_slider", [0.125, 1.0]),
                                        ("method_select", list(C.METHODS))])
def test_jeder_regler_an_minimum_und_maximum(key, values):
    at = _fresh_app(b=100)
    for v in values:
        widget = next(w for art in ("selectbox", "select_slider", "number_input") for w in getattr(at, art) if w.key == key)
        widget.set_value(v).run()
        _ok(at, (key, v))


def test_zufalls_seed_an_den_grenzen():
    at = _fresh_app(b=100)
    for v in (0, C.SEED_MAX):
        at.sidebar.number_input(key="seed_input").set_value(v).run()
        _ok(at, v)


def test_alle_regler_zugleich_am_maximum_und_am_minimum():
    """Größter Fall: F2, B = 10 000, Thompson (teuerste Rechnung); kleinster Fall: N1, B = 100, naiv, Breite 0,125."""
    for params in (dict(inst="F2", b=10000, breite=1.0, v="thompson", seed=C.SEED_MAX), dict(inst="N1", b=100, breite=0.125, v="naiv", seed=0)):
        at = _fresh_app(**params)
        assert at.sidebar.selectbox(key="inst_select").value == params["inst"]
        assert at.sidebar.select_slider(key="budget_slider").value == params["b"]
        assert len(at.metric) == 4


@pytest.mark.parametrize("name", list(C.INSTANCES))
def test_jede_instanz_an_den_budgeträndern_und_jeder_breite(name):
    at = _fresh_app(inst=name, b=100)
    for width in C.WIDTHS:
        at.sidebar.select_slider(key="width_slider").set_value(width).run()
        _ok(at, (name, width))


def test_budget_zwischen_zwei_tabellenwerten_wird_benannt():
    at = _fresh_app(b=200)
    assert any("nächster vorgerechneter Wert" in c.value for c in at.caption)
    at = _fresh_app(b=1000)
    assert not any("nächster vorgerechneter Wert" in c.value for c in at.caption)


def test_permalink_mit_unsinn_wird_begrenzt():
    at = _fresh_app(inst="XX", b=73, breite=9, v="quatsch", seed="abc")
    assert at.sidebar.selectbox(key="inst_select").value == C.DEFAULT_INSTANCE
    assert at.sidebar.select_slider(key="budget_slider").value == 100
    assert at.sidebar.select_slider(key="width_slider").value == 1.0
    assert at.sidebar.selectbox(key="method_select").value == C.DEFAULT_METHOD
    assert at.sidebar.number_input(key="seed_input").value == C.DEFAULT_SEED


def test_permalink_wird_uebernommen():
    at = _fresh_app(inst="F2", b=300, breite=0.25, v="erst", seed=17)
    assert at.sidebar.selectbox(key="inst_select").value == "F2"
    assert at.sidebar.select_slider(key="width_slider").value == 0.25
    assert at.sidebar.selectbox(key="method_select").value == "erst"
    assert at.sidebar.number_input(key="seed_input").value == 17


def test_standard_verdikte_in_der_app():
    at = _fresh_app()
    warnings = [w.value for w in at.warning]
    assert any("laufen auseinander" in w for w in warnings)
    assert any("Verhältnis-Verfahren liegt vorn" in s.value for s in at.success)
