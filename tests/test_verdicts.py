"""Verdikte (reine Funktionen) an handgesetzten Werten: Schwellen, Gleichstand, Regret 0."""

import math

import numpy as np
import pytest

import bbu_constants as C
import bbu_evaluation as ev
import bbu_tables as T
import bbu_vehicle as V


def test_zahlformat():
    assert ev.zahl(0.4) == "0,40" and ev.zahl(-0.0001, 1) == "0,0" and ev.zahl(-1.25, 1) == "-1,2"
    assert ev.ganz(25000) == "25.000" and ev.prozent(0.4) == "40,0 %" and ev.width_text(0.125) == "0,125" and ev.width_text(1.0) == "1"


def test_wachstum_schwellen():
    B = (300, 1000, 3000, 10000)
    linear = [b * 0.5 for b in B]
    assert ev.growth(B, linear, [1.0] * 4)[0] == "linear"
    assert ev.growth(B, [b**0.5 for b in B], [0.01] * 4)[0] == "unterlinear"
    assert ev.growth(B, [b**0.8 for b in B], [0.01] * 4)[0] == "unklar"
    assert ev.growth(B, [b**C.LINEAR_MIN for b in B], [0.01] * 4)[0] in ("linear", "unklar")     # Messerschneide: nur Lage prüfen
    assert ev.growth(B, [b**0.95 for b in B], [0.01] * 4)[1] == pytest.approx(0.95)


def test_wachstum_nur_mit_drei_signifikanten_zellen():
    B = (300, 1000, 3000, 10000)
    assert ev.growth(B, [0.0, 0.0, 30.0, 90.0], [1.0] * 4) == ("unklar", None, 2, None)
    verdict, slope, n, last = ev.growth(B, [0.0, 10.0, 30.0, 90.0], [1.0] * 4)
    assert n == 3 and slope is not None and last == pytest.approx(math.log(3) / math.log(10 / 3))
    assert ev.growth(B, [1.0, 1.0, 1.0, 1.0], [5.0] * 4) == ("unklar", None, 0, None)
    assert ev.growth(B, [-4.0, -4.0, -4.0, -4.0], [0.1] * 4) == ("unklar", None, 0, None)
    assert "2 von 4" in ev.growth_text("unklar", None, 2, None) and "0,50" in ev.growth_text("unterlinear", 0.5, 4, 0.4)


def test_wachstum_fallende_kurve_ist_nicht_linear():
    """Gesamtsteigung über 0,9, aber der letzte Abschnitt flacht ab (Kappung): kein „linear“; ebenso keine „unterlinear“-Aussage bei steiler werdender Kurve."""
    B = (300, 1000, 3000, 10000)
    verdict, slope, _, last = ev.growth(B, [1.2, 8.9, 26.5, 54.0], [0.1] * 4)
    assert slope >= C.LINEAR_MIN and last <= C.SUBLINEAR_MAX and verdict == "unklar"
    verdict, slope, _, last = ev.growth(B, [10.0, 11.0, 12.0, 40.0], [0.1] * 4)
    assert slope <= C.SUBLINEAR_MAX and last >= C.LINEAR_MIN and verdict == "unklar"
    assert "letzter Abschnitt" in ev.growth_text(verdict, slope, 4, last)


def test_rangfolgen():
    assert ev.diverges(V.get("F1")) and ev.diverges(V.get("F2")) and ev.diverges(V.get("S1"))
    assert not ev.diverges(V.get("N1")) and not ev.diverges(V.get("N2"))
    assert ev.rankings(V.get("F1")) == ([0, 1, 2], [1, 2, 0])
    assert ev.fixed_share(V.get("F1")) == pytest.approx((0.9 / 0.9) / (0.5 / 0.2))
    assert ev.fixed_share(V.get("S1")) == pytest.approx((0.9 / 0.7) / (0.6 / 0.45))
    kind, text = ev.verdict_rankings({}, V.get("F1"), 0.5, 1000)
    assert kind == "warning" and "40,0 %" in text


def test_rangfolgen_verdikt_haengt_an_der_breite():
    def fake(other):
        return {"cells": {"N1": {"naiv": {"0.125": {"1000": {"other": other}}}}}}

    kind, text = ev.verdict_rankings(fake(0.0), V.get("N1"), 0.125, 1000)
    assert kind == "info" and "in keinem der 300 Läufe" in text
    kind, text = ev.verdict_rankings(fake(0.24), V.get("N1"), 0.125, 1000)
    assert kind == "info" and "24,0 %" in text and "Breite 0,125" in text


def test_fuehrung_und_gleichstand():
    assert ev.leader(0.5, 0.5) == 0 and ev.leader(0.5 + 0.99 * C.SHARE_TIE, 0.5) == 0
    assert ev.leader(0.6, 0.5) == 1 and ev.leader(0.5, 0.6) == -1


def _table(naiv, quot, quotk=None):
    """Kleine erfundene Tabelle für die Verdikttexte: nur die gelesenen Felder."""
    def cells(value):
        return {f"{w:g}": {str(b): {"share": value, "regret": 10.0, "se": 1.0} for b in C.TABLE_BUDGETS} for w in C.WIDTHS}

    return {"cells": {name: {"naiv": cells(naiv), "quot": cells(quot), "quotk": cells(quotk if quotk is not None else quot)} for name in C.INSTANCES}}


@pytest.mark.parametrize("name,naiv,quot,kind,teil", [
    ("F1", 0.4, 0.9, "success", "Verhältnis-Verfahren liegt vorn"),
    ("F1", 0.9, 0.4, "warning", "trotzdem liegt naiv hier vorn"),
    ("F1", 0.5, 0.501, "info", "gleichauf"),
    ("N1", 0.9, 0.8, "info", "hier liegt naiv vorn"),
    ("N1", 0.8, 0.9, "success", "trotzdem liegt das Verhältnis-Verfahren vorn"),
    ("N1", 0.9, 0.9, "info", "gleichauf"),
])
def test_vergleichsverdikt(name, naiv, quot, kind, teil):
    k, text = ev.verdict_compare(_table(naiv, quot), V.get(name), 0.5, 1000)
    assert k == kind and teil in text


def test_breiten_verdikt():
    table = _table(0.4, 0.9)
    kind, text = ev.verdict_sweep(table, V.get("F1"), 1000)
    assert kind == "success" and "der Quotient vorn bei Breite 1, 0,5, 0,25, 0,125" in text
    table["cells"]["F1"]["naiv"]["0.125"] = {str(b): {"share": 0.99, "regret": 1.0, "se": 1.0} for b in C.TABLE_BUDGETS}
    kind, text = ev.verdict_sweep(table, V.get("F1"), 1000)
    assert kind == "warning" and "naiv vorn bei Breite 0,125" in text


def test_preis_des_unbekannten_verbrauchs():
    table = _table(0.4, 0.9)
    assert ev.unknown_cost_ratio(table, "F1", 0.5, 1000) == pytest.approx(1.0)
    table["cells"]["F1"]["quotk"]["0.5"]["1000"]["regret"] = 1.0            # unter 2 SE: nicht bestimmbar
    assert ev.unknown_cost_ratio(table, "F1", 0.5, 1000) is None


def test_einzellauf_verdikt():
    inst = V.get("F1")
    kind, text = ev.verdict_run(inst, "naiv", 1000, 400.0, 2500.0, [900, 10, 5])
    assert kind == "warning" and "16,0 %" in text and "Station A" in text and "nicht die Station" in text
    kind, text = ev.verdict_run(inst, "quotk", 1000, 2510.0, 2500.0, [1, 5000, 1])
    assert kind == "success" and "Mehr als das Orakel" in text and "Das ist die Station" in text
    kind, text = ev.verdict_run(inst, "quot", 1000, 2000.0, 2500.0, [10, 4000, 1])
    assert kind == "info" and "Mehr als das Orakel" not in text


def test_erst_verdikt(table):
    assert ev.verdict_explore(table, V.get("F1"))[0] == "warning"
    fake = {"cells": {"F1": {"erst": {"-": {str(b): {"wrong": 0.0} for b in C.TABLE_BUDGETS}}}}}
    kind, text = ev.verdict_explore(fake, V.get("F1"))
    assert kind == "success" and "nicht, dass es unmöglich ist" in text


def test_verdikte_aller_presets_und_instanzen(table):
    """Jede Instanz und jede Breite liefert die erwartete Art von Vergleichsverdikt."""
    for name in C.INSTANCES:
        for width in C.WIDTHS:
            for budget in C.TABLE_BUDGETS:
                kind, text = ev.verdict_compare(table, V.get(name), width, budget)
                assert kind in ("success", "info", "warning") and str(budget)[0] in text
    assert ev.verdict_compare(table, V.get("F1"), 0.5, 1000)[0] == "success"
    assert ev.verdict_compare(table, V.get("N1"), 0.5, 1000)[0] == "info"


def test_cap_zeilen(table):
    rows = ev.cap_rows(table)
    assert [r["budget"] for r in rows] == list(C.TABLE_LONG_BUDGETS)
    assert [r["budget"] for r in ev.cap_rows(table, "S1", 0.5)] == list(C.TABLE_LONG_BUDGETS)
