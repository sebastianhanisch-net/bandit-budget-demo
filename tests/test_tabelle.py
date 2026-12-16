"""Stichproben: die vorgerechnete Tabelle passt zu den Rechenfunktionen (Budgets 100 bis 1000; Toleranz statt Bitgleichheit, weil Beta-Umkehrwerte je Plattform
in der letzten Stelle abweichen können). Die großen Budgets rechnet nur `tools/bbu_tabellen.py`."""

import pytest

import bbu_algorithms as A
import bbu_constants as C
import bbu_tables as T
import bbu_vehicle as V


def _close(got, want):
    assert got["share"] == pytest.approx(want["share"], rel=2e-3)
    assert got["regret"] == pytest.approx(want["regret"], abs=max(0.5, 0.02 * abs(want["regret"])))
    assert got["oracle"] == pytest.approx(want["oracle"], rel=1e-3)


@pytest.mark.parametrize("name,method,width", [
    ("F1", "naiv", 1.0), ("F1", "quot", 0.5), ("F1", "quotk", 0.25), ("F1", "thompson", 0.5), ("F1", "erst", 0.5),
    ("F2", "quot", 0.125), ("N1", "naiv", 0.125), ("N2", "quotk", 0.5), ("S1", "quot", 1.0),
])
def test_zelle_neu_gerechnet(table, name, method, width):
    fresh = T.cell(name, method, width, budgets=(100, 300))
    for b in ("100", "300"):
        want = table["cells"][name][method][T.width_key(method, width)][b]
        _close(fresh[b], want)


def test_zelle_bei_groesserem_budget(table):
    fresh = T.cell("F1", "naiv", 1.0, budgets=(1000,))["1000"]
    _close(fresh, table["cells"]["F1"]["naiv"]["1"]["1000"])
    assert fresh["other"] == pytest.approx(table["cells"]["F1"]["naiv"]["1"]["1000"]["other"], abs=0.02)


@pytest.mark.parametrize("width", C.CAP_WIDTHS)
@pytest.mark.parametrize("key,cap", [("mit Kappung", True), ("ohne Kappung", False)])
def test_kappung_neu_gerechnet(table, key, cap, width):
    fresh = T.cap_cell("S1", cap, (100, 300), width)
    for b in ("100", "300"):
        want = table["cap"]["S1"][f"{width:g}"][key][b]
        assert fresh[b]["regret"] == pytest.approx(want["regret"], abs=0.1)
        assert fresh[b]["pulls"][0] == pytest.approx(want["pulls"][0], rel=2e-2)


def test_tabelle_vollstaendig(table):
    assert set(table["cells"]) == set(C.INSTANCES)
    for name, methods in table["cells"].items():
        assert set(methods) == set(C.METHODS)
        for method, widths in methods.items():
            assert set(widths) == {T.width_key(method, w) for w in (C.WIDTHS if method in C.WIDTH_METHODS else (C.DEFAULT_WIDTH,))}
            for cells in widths.values():
                assert set(cells) == {str(b) for b in C.TABLE_BUDGETS}
                assert all(len(x["pulls"]) == V.get(name).K for x in cells.values())
    assert set(table["cap"]["S1"]) == {f"{w:g}" for w in C.CAP_WIDTHS}
    assert all(set(x) == set(T.CAP_METHODS) for x in table["cap"]["S1"].values())


def test_orakel_in_der_tabelle_ist_das_orakel():
    inst = V.get("F1")
    out = A.oracle(inst, (100,), C.TABLE_RUNS, C.TABLE_SEED)[100]
    assert out.pulls[:, inst.best_ratio].sum() == out.pulls.sum()
