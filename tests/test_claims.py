"""Jede Zahl und jede Befund-Aussage aus README, App-Texten und Preset-Hilfen, gerechnet über dieselben Funktionen wie die App.

Die Werte stammen aus `bbu_tabelle.json` (gelesen über `bbu_tables`); dass die Tabelle zu den Rechenfunktionen passt, prüft `tests/test_tabelle.py`."""

import pytest

import bbu_algorithms as A
import bbu_constants as C
import bbu_evaluation as ev
import bbu_tables as T
import bbu_vehicle as V

B = C.TABLE_BUDGETS
W = C.WIDTHS
NAMES = tuple(C.INSTANCES)
SAME = ("N1", "N2")               # gleiche Spitze beider Rangfolgen
APART = ("F1", "F2", "S1")        # verschiedene Spitzen


@pytest.fixture(scope="module")
def c(table):
    def cell(name, method, width, budget):
        return T.get(table, name, method, width, budget)

    return cell


def span(values, digits):
    return round(min(values), digits), round(max(values), digits)


def test_messaufbau(table):
    assert table["meta"]["runs"] == 300 and table["meta"]["seed"] == C.TABLE_SEED == 20261216
    assert table["meta"]["budgets"] == [100, 300, 1000, 3000, 10000]
    assert W == (1.0, 0.5, 0.25, 0.125) and C.EXPLORE_N0 == 20 and C.KAPPA == 10.0


def test_instanzen_wie_in_der_readme():
    assert C.INSTANCES["F1"] == ((0.9, 0.5, 0.3), (0.9, 0.2, 0.25))
    assert C.INSTANCES["S1"] == ((0.9, 0.6), (0.7, 0.45))
    assert [round(float(x), 2) for x in V.get("F1").ratio] == [1.0, 2.5, 1.2]
    assert [round(float(x), 2) for x in V.get("S1").ratio] == [1.29, 1.33]
    assert ev.fixed_share(V.get("F1")) == pytest.approx(0.40)
    assert ev.fixed_share(V.get("F2")) == pytest.approx(0.45)
    assert round(ev.fixed_share(V.get("S1")), 3) == 0.964


def test_naiv_in_den_getrennten_instanzen(c, table):
    for name, lo, hi in (("F1", 0.400, 0.438), ("F2", 0.450, 0.487), ("S1", 0.964, 0.970)):
        shares = [c(name, "naiv", w, b)["share"] for w in W for b in B]
        assert span(shares, 3) == (lo, hi), (name, span(shares, 3))
    for name, lo, hi in (("F1", 1.00, 1.02), ("F2", 1.00, 1.01), ("S1", 1.01, 1.03)):
        slopes = [ev.growth_of(table, name, "naiv", w) for w in W]
        assert all(x[0] == "linear" for x in slopes)
        assert span([x[1] for x in slopes], 2) == (lo, hi), (name, span([x[1] for x in slopes], 2))


def test_quotient_in_f1(c, table):
    slopes = [ev.growth_of(table, "F1", "quot", w) for w in W]
    assert all(x[0] == "unterlinear" for x in slopes)
    assert span([x[1] for x in slopes], 2) == (0.09, 0.41)
    assert min(c("F1", "quot", w, 10000)["share"] for w in W) == pytest.approx(0.973, abs=5e-4)
    assert round(c("F1", "quot", 1.0, 100)["share"], 3) == 0.799 and round(c("F1", "quot", 0.5, 100)["share"], 3) == 0.824


def test_naiv_gegen_quotient_bei_gleicher_breite(c):
    """F1, F2, S1: der Quotient liegt in allen 20 Zellen (4 Breiten, 5 Budgets) vorn."""
    for name, lo, hi in (("F1", 37.2, 59.8), ("F2", 9.7, 54.5), ("S1", 1.4, 3.1)):
        leads = [100 * (c(name, "quot", w, b)["share"] - c(name, "naiv", w, b)["share"]) for w in W for b in B]
        assert min(leads) > 0, name
        assert span(leads, 1) == (lo, hi), (name, span(leads, 1))


def test_naiv_vorn_oder_gleichauf_bei_gleicher_spitze(c, table):
    for name in SAME:
        for w in (1.0, 0.5, 0.25):
            for b in B:
                assert ev.leader(c(name, "naiv", w, b)["share"], c(name, "quot", w, b)["share"]) >= 0, (name, w, b)
    leads = [100 * (c(n, "naiv", w, b)["share"] - c(n, "quot", w, b)["share"]) for n in SAME for w in (1.0, 0.5, 0.25) for b in B]
    assert span(leads, 1) == (0.1, 15.5)
    behind = [100 * (c(n, "quot", 0.125, b)["share"] - c(n, "naiv", 0.125, b)["share"]) for n in SAME for b in B]
    assert min(behind) > 0 and span(behind, 1) == (3.1, 6.0)
    assert (round(c("N1", "naiv", 0.125, 10000)["regret"]), round(c("N1", "naiv", 0.125, 10000)["se"])) == (638, 87)
    assert (round(c("N2", "naiv", 0.125, 10000)["regret"]), round(c("N2", "naiv", 0.125, 10000)["se"])) == (1207, 235)
    assert [round(100 * c(n, "naiv", 0.125, 1000)["other"], 1) for n in SAME] == [23.7, 8.0]


def test_rangfolgen_verdikt_bei_gleicher_spitze(table):
    for name, share in (("N1", "23,7 %"), ("N2", "8,0 %")):
        assert share in ev.verdict_rankings(table, V.get(name), 0.125, 1000)[1]
        assert "in keinem der 300 Läufe" in ev.verdict_rankings(table, V.get(name), 0.5, 1000)[1]


def test_kleine_breite_mit_anderen_seeds():
    """N1, N2, B = 100, Breite 0,125: der Vorsprung des Quotienten ist mit anderen Seeds kleiner als mit dem Tabellen-Seed."""
    leads = []
    for name in SAME:
        inst = V.get(name)
        for seed in (1, 3, 4, 5):
            oracle = A.oracle(inst, (100,), 300, seed)[100].yields.mean()
            naive, quot = (A.simulate(m, inst, (100,), 300, 0.125, seed)[100].yields.mean() for m in ("naiv", "quot"))
            leads.append(100 * (quot - naive) / oracle)
    assert min(leads) == pytest.approx(1.29, abs=0.05) and max(leads) == pytest.approx(3.93, abs=0.05)


def test_beste_breite_je_verfahren(c):
    """Jedes Verfahren mit seiner besten der vier Breiten; Unterschied Quotient minus naiv in Prozentpunkten."""
    def gap(name, b):
        return 100 * (max(c(name, "quot", w, b)["share"] for w in W) - max(c(name, "naiv", w, b)["share"] for w in W))

    assert all(gap(n, b) > 0 for n in APART for b in B)
    assert span([gap("S1", b) for b in B], 1) == (2.1, 2.8)
    assert span([-gap("N1", b) for b in B], 1) == (0.1, 0.8)
    assert span([gap("N2", b) for b in B], 2) == (0.01, 0.34)


def test_s1_quotient_je_breite(c, table):
    got = [ev.growth_of(table, "S1", "quot", w) for w in W]
    assert [x[0] for x in got] == ["linear", "unklar", "unklar", "unklar"]
    assert [round(x[1], 2) for x in got] == [1.03, 0.92, 0.73, 0.73]
    assert [round(x[3], 2) for x in got[1:]] == [0.79, 0.63, 0.65]
    assert round(c("S1", "quot", 1.0, 10000)["regret"]) == 141
    assert span([c("S1", "quot", w, b)["share"] for w in W for b in B], 3) == (0.982, 0.995)


def test_breite_bestimmt_die_absoluten_zahlen(c):
    assert [round(c("F1", "quot", w, 1000)["regret"]) for w in W] == [312, 119, 37, 15]
    assert [round(c("F1", "quot", w, 1000)["share"], 3) for w in W] == [0.875, 0.953, 0.985, 0.994]


def test_preis_des_unbekannten_verbrauchs(table):
    for name, lo, hi in (("F1", 6.6, 10.2), ("F2", 7.8, 17.7), ("N1", 2.0, 4.3)):
        ratios = [ev.unknown_cost_ratio(table, name, w, 1000) for w in (1.0, 0.5, 0.25)]
        assert span(ratios, 1) == (lo, hi), (name, span(ratios, 1))
    for name in ("F1", "F2", "N1"):                 # alle Budgets, Breite 0,25 bis 1: mindestens 1,5-fach
        assert min(ev.unknown_cost_ratio(table, name, w, b) for w in (1.0, 0.5, 0.25) for b in B) >= 1.5
    for name in NAMES:                              # Breite 0,125: in allen bestimmbaren Zellen unter 1
        values = [ev.unknown_cost_ratio(table, name, 0.125, b) for b in B]
        assert all(v < 1 for v in values if v is not None), name
    assert round(ev.unknown_cost_ratio(table, "S1", 0.25, 1000), 2) == 0.66
    assert round(ev.unknown_cost_ratio(table, "S1", 0.5, 1000), 2) == 1.75
    n2 = [ev.unknown_cost_ratio(table, "N2", w, b) for w in (1.0, 0.5, 0.25) for b in B]
    known = [T.get(table, "N2", "quotk", w, b)["regret"] for w in (1.0, 0.5, 0.25) for b in B]
    assert span(n2, 0) == (7, 375) and span(known, 1) == (1.7, 2.8)


def test_instabile_kleine_breite_bei_bekanntem_verbrauch(c, table):
    """F1 und F2, Breite 0,125, B = 10 000: Regret mit bekanntem Verbrauch hoch und stark streuend, bei Breite 0,25 klein."""
    for name, hi, se, low in (("F1", 465, 121, 7), ("F2", 679, 148, 10)):
        x = c(name, "quotk", 0.125, 10000)
        assert (round(x["regret"]), round(x["se"])) == (hi, se)
        assert round(c(name, "quotk", 0.25, 10000)["regret"]) == low
    assert ev.growth_of(table, "F1", "quotk", 0.125)[0] == "unterlinear" and round(ev.growth_of(table, "F1", "quotk", 0.125)[1], 2) == 0.64


def test_thompson_und_quotient_bekannt(c, table):
    assert [round(c("F1", "thompson", 0.5, b)["regret"], 1) for b in (100, 10000)] == [7.1, 11.8]
    assert [round(c("F1", "quotk", 0.5, b)["regret"], 1) for b in (100, 10000)] == [7.2, 16.4]
    assert [round(c("F1", "thompson", 0.5, b)["share"], 3) for b in (100, 10000)] == [0.972, 1.0]
    assert round(ev.growth_of(table, "F1", "thompson", 0.5)[1], 2) == 0.11


def test_erst_erkunden(c, table):
    wrong = [round(100 * c(n, "erst", 0.5, 10000)["wrong"], 1) for n in NAMES]
    assert wrong == [5.0, 7.3, 15.0, 0.0, 45.7]
    for name in NAMES:                              # dieselben Festlegungen bei jedem Budget
        assert len({c(name, "erst", 0.5, b)["wrong"] for b in B}) == 1
    for name in ("F1", "F2", "N1", "N2"):
        for w in (1.0, 0.5):
            assert c(name, "erst", w, 100)["share"] > c(name, "quot", w, 100)["share"], (name, w)
    for w in (1.0, 0.5):
        assert c("S1", "quot", w, 100)["share"] > c("S1", "erst", w, 100)["share"]
    ahead = [100 * (c(n, "quot", 0.25, 100)["share"] - c(n, "erst", 0.25, 100)["share"]) for n in ("F1", "F2", "N2")]
    assert span(ahead, 1) == (5.4, 7.8)
    assert abs(c("N1", "quot", 0.25, 100)["share"] - c("N1", "erst", 0.25, 100)["share"]) < 0.01
    for w in W:
        assert abs(c("S1", "quot", w, 100)["share"] - c("S1", "erst", w, 100)["share"]) < 0.01, w
    for name in ("F1", "F2", "N1", "N2"):
        assert c(name, "quot", 0.125, 100)["share"] > c(name, "erst", 0.125, 100)["share"], name
    assert [round(100 * c("S1", m, 0.125, 100)["share"], 1) for m in ("erst", "quot")] == [98.4, 98.3]
    assert [round(100 * c("F1", m, 0.5, 100)["share"], 1) for m in ("erst", "quot")] == [84.7, 82.4]
    assert (round(c("F1", "erst", 0.5, 10000)["regret"]), round(c("F1", "erst", 0.5, 10000)["se"])) == (682, 163)
    assert round(c("F1", "quot", 0.5, 10000)["regret"]) == 198


def test_kappung_in_s1(table):
    rows = {r["budget"]: r for r in ev.cap_rows(table)}
    assert [round(rows[b]["arm_cap"]) for b in (1000, 3000, 10000, 30000, 100000)] == [1, 54, 2815, 5526, 9769]
    assert [round(rows[b]["regret_cap"], 1) for b in (100, 300, 1000, 3000)] == [0.0, 0.0, 0.0, 1.6]
    assert [round(rows[b]["regret_cap"]) for b in (10000, 30000, 100000)] == [94, 187, 325]
    assert [round(rows[b]["regret_free"]) for b in (100, 300, 1000, 3000, 10000, 30000, 100000)] == [2, 5, 15, 38, 94, 187, 325]
    assert all(rows[b]["regret_cap"] < 1 for b in (100, 300, 1000))
    for b in (10000, 30000, 100000):
        assert abs(rows[b]["regret_cap"] - rows[b]["regret_free"]) <= 1.0
    kind, text = ev.verdict_cap(table)
    assert "bis B = 1.000" in text and "Ab B = 10.000" in text and "1,65 / 0,99 / 0,59 / 0,40" in text


def test_kappung_bei_der_voreinstellung(table):
    rows = ev.cap_rows(table, "S1", 0.5)
    by_budget = {r["budget"]: r for r in rows}
    assert [round(by_budget[b]["regret_cap"], 1) for b in (1000, 3000)] == [8.9, 26.5]
    assert [round(by_budget[b]["regret_cap"]) for b in (10000, 30000, 100000)] == [54, 83, 119]
    assert [round(v, 2) for v in ev.section_slopes(rows, "regret_cap", (300, 1000, 3000, 10000, 30000))] == [1.65, 0.99, 0.59, 0.4]
    got = ev.growth_of(table, "S1", "quotk", 0.5)
    assert got[0] == "unklar" and round(got[1], 2) == 1.07 and round(got[3], 2) == 0.59


def test_verdikt_in_s1_mit_bekanntem_verbrauch_bleibt_unklar(table):
    """Der Regret ist bei kleinen Budgets ein Bruchteil eines Erfolgs; nur 2 Zellen zählen (Breite 1)."""
    assert ev.growth_of(table, "S1", "quotk", 1.0) == ("unklar", None, 2, None)


def test_orakel_nahe_am_lp_wert(table, c):
    worst = max(abs(c(name, "naiv", 0.5, b)["oracle"] / V.lp_value(V.get(name), b) - 1) for name in NAMES for b in B)
    assert worst <= 0.0031


def test_zeit_als_zweite_groesse():
    assert V.lp_fixed_arm((0.9, 0.5), (0.9, 0.1), 300, 1000)[0] == pytest.approx(500)
    assert V.lp_mixture((0.9, 0.5), (0.9, 0.1), 300, 1000) == (pytest.approx(600), pytest.approx(0.25))


def test_preset_hilfen():
    assert "1,29 gegen 1,33" in C.PRESET_HELP["S1: fast gleich"]
    assert not ev.diverges(V.get("N1"))
