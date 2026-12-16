"""Orakel-Tests: unabhängige Rechenwege für die LP-Werte, die feste Zuordnung und das Orakel (DEMO-PLAYBOOK §12)."""

from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog

import bbu_algorithms as A
import bbu_rng as R
import bbu_vehicle as V


def _random_instance(i, K):
    theta = R.uniform(11, R.STREAM_REWARD, i, np.arange(K), 0)
    cost = 0.05 + 0.95 * R.uniform(11, R.STREAM_COST, i, np.arange(K), 0)
    return V.Instance("z", theta, cost)


def test_lp_wert_mit_einer_ressource_gleicht_dem_loeser():
    for i in range(200):
        inst = _random_instance(i, 2 + i % 5)
        res = linprog(-inst.theta, A_ub=inst.cost[None, :], b_ub=[50.0], bounds=[(0, None)] * inst.K, method="highs")
        assert -res.fun == pytest.approx(V.lp_value(inst, 50), rel=1e-7)


def test_lagrange_preis_waehlt_denselben_arm_wie_das_verhaeltnis():
    for i in range(2000):
        inst = _random_instance(i, 2 + i % 6)
        lam = float(inst.ratio.max())
        net = inst.theta - lam * inst.cost
        assert net.max() <= 1e-9
        assert abs(net[inst.best_ratio]) <= 1e-9


def test_mischung_und_fester_arm_mit_zwei_groessen():
    """LP mit Vorrat und Zeit: Löser gegen die geschlossene Lösung; das Beispiel der App: 500 gegen 600."""
    res = linprog([-0.9, -0.5], A_ub=[[1, 1], [0.9, 0.1]], b_ub=[1000, 300], bounds=[(0, None)] * 2, method="highs")
    value, p = V.lp_mixture((0.9, 0.5), (0.9, 0.1), 300, 1000)
    assert -res.fun == pytest.approx(600) and value == pytest.approx(600) and p == pytest.approx(0.25)
    assert V.lp_fixed_arm((0.9, 0.5), (0.9, 0.1), 300, 1000) == (500.0, 1)
    for i in range(300):
        inst = _random_instance(i, 2)
        B, T = 20 + i, 100 + 3 * i
        res = linprog(-inst.theta, A_ub=[[1, 1], inst.cost], b_ub=[T, B], bounds=[(0, None)] * 2, method="highs")
        got = V.lp_mixture(tuple(inst.theta), tuple(inst.cost), B, T)[0]
        assert got == pytest.approx(-res.fun, rel=1e-7)


def test_orakel_ist_besser_als_jede_feste_station_im_mittel():
    inst = V.get("F2")
    oracle = A.oracle(inst, (200,), 200, seed=5)[200].yields.mean()
    for a in range(inst.K):
        single = V.Instance("a", inst.theta[a:a + 1], inst.cost[a:a + 1])
        fixed = A.oracle(single, (200,), 200, seed=5)[200].yields.mean()
        assert oracle >= fixed - 1.0


def test_alle_politiken_der_kleinen_instanz_von_hand_durchzaehlen():
    """Fester Verbrauch 3/4 und 1/4, Vorrat 3: jede Folge aufzählen; das Maximum ist 6 (zwölfmal B)."""
    best = 0.0
    for length in range(1, 13):
        for seq in product((0, 1), repeat=length):
            if sum((3, 1)[a] for a in seq) <= 12:
                best = max(best, sum((0.9, 0.5)[a] for a in seq))
    assert best == pytest.approx(6.0)
