"""Eigenschaften: Orakel gegen LP-Wert, gleiche Kosten, Kopplung, Monotonie im Budget."""

import numpy as np
import pytest

import bbu_algorithms as A
import bbu_constants as C
import bbu_vehicle as V


@pytest.mark.parametrize("name", list(C.INSTANCES))
def test_orakel_liegt_im_rahmen_des_lp_wertes(name):
    """Mittel des Orakel-Ertrags ≤ B · max θ/c + 3 Standardfehler und ≥ B · max θ/c − Endeffekt − 3 Standardfehler (der Endeffekt ist höchstens θ/c)."""
    inst = V.get(name)
    for B in (100, 500):
        y = A.oracle(inst, (B,), 300, seed=123)[B].yields
        se = y.std(ddof=1) / np.sqrt(len(y))
        lp = V.lp_value(inst, B)
        assert y.mean() <= lp + 3 * se
        assert y.mean() >= lp - float(inst.ratio.max()) - 3 * se


def test_gleiche_kosten_grosses_budget_naiv_wie_quotient_bekannt():
    inst = V.get("N1")
    a = A.simulate("naiv", inst, (1000,), 100, 0.5)[1000].yields.mean()
    b = A.simulate("quotk", inst, (1000,), 100, 0.5)[1000].yields.mean()
    oracle = A.oracle(inst, (1000,), 100)[1000].yields.mean()
    assert abs(a - b) / oracle < 0.05


def test_gekoppelte_ziehungen_sind_verfahrensunabhaengig():
    """Die j-te Ziehung an einer Station hat denselben Verbrauch, gleich welches Verfahren sie macht."""
    inst = V.get("F1")
    _, r1 = A.simulate("naiv", inst, (80,), 1, 0.5, seed=7, record=True)
    _, r2 = A.simulate("quot", inst, (80,), 1, 0.5, seed=7, record=True)
    for rec in (r1, r2):
        costs = np.diff(np.concatenate([[0.0], rec.spent]))
        for arm in range(inst.K):
            idx = np.flatnonzero(rec.arms == arm)
            expected = V.costs(inst, 7, 0, arm, np.arange(len(idx)))
            assert np.allclose(costs[idx], expected, atol=1e-9)


@pytest.mark.parametrize("method", list(C.METHODS))
def test_mehr_budget_nie_weniger_ziehungen_und_ertrag(method):
    inst = V.get("F1")
    out = A.simulate(method, inst, (50, 100, 200), 20, 0.5, seed=11)
    assert np.all(out[100].pulls >= out[50].pulls) and np.all(out[200].pulls >= out[100].pulls)
    assert np.all(out[200].yields >= out[50].yields - 1e-9)


@pytest.mark.parametrize("width", C.WIDTHS)
def test_alle_stationen_werden_mindestens_einmal_gezogen(width):
    inst = V.get("F2")
    out = A.simulate("quotk", inst, (100,), 20, width, seed=2)[100]
    assert np.all(out.pulls >= 1)


def test_erst_erkunden_legt_sich_fest():
    inst = V.get("F2")
    out = A.simulate("erst", inst, (300,), 50, 0.5, seed=3)[300]
    extra = out.pulls - C.EXPLORE_N0
    assert np.all((extra > 0).sum(axis=1) == 1)          # nach den 20 je Station nur noch eine


def test_seed_aendert_die_ziehungen():
    inst = V.get("F1")
    a = A.simulate("naiv", inst, (100,), 5, 0.5, seed=1)[100]
    b = A.simulate("naiv", inst, (100,), 5, 0.5, seed=2)[100]
    assert a.pulls.tolist() != b.pulls.tolist()
