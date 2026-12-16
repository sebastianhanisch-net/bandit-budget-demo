"""Kern gegen Handrechnung (Brüche) und gegen eine unabhängige Skalar-Fassung."""

from fractions import Fraction
import math

import numpy as np
import pytest

import bbu_algorithms as A
import bbu_constants as C
import bbu_rng as R
import bbu_vehicle as V

HAND = V.Instance("hand", np.array([0.9, 0.5]), np.array([0.75, 0.25]))     # 3/4 und 1/4 sind dyadisch, also exakt


def test_splitmix_gleicht_der_skalarfassung():
    mask = (1 << 64) - 1

    def scalar(seed, i):
        z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)

    idx = np.array([0, 1, 2, 1000, 2**40 + 5], dtype=np.uint64)
    for seed in (0, 1, 12345, C.SEED_MAX):
        assert R.splitmix_u64(seed, idx).tolist() == [scalar(seed, int(i)) for i in idx]
    u = R.uniform(7, R.STREAM_COST, 3, np.arange(3), 5)
    assert u.tolist() == [((scalar(7, (R.STREAM_COST << 48) | (3 << 32) | (a << 24) | 5) >> 11) + 0.5) / 2**53 for a in range(3)]
    assert np.all((u > 0) & (u < 1))


def test_hand_orakel_und_gierig_mit_bekanntem_theta():
    oracle = A.oracle(HAND, (3,), 1, fixed_cost=True)[3]
    assert HAND.best_ratio == 1 and HAND.best_draw == 0
    budget = Fraction(3)
    n_oracle = budget / Fraction(1, 4)
    assert n_oracle == 12
    assert oracle.pulls[0].tolist() == [0, 12]
    assert oracle.yields[0] == pytest.approx(float(12 * Fraction(1, 2)), abs=1e-12)
    n_greedy = int(budget // Fraction(3, 4))
    greedy = n_greedy * Fraction(9, 10)
    assert (n_greedy, greedy) == (4, Fraction(18, 5))
    assert greedy / 6 == Fraction(3, 5) and 6 - greedy == Fraction(12, 5)


def test_hand_naives_ucb1_folge():
    """Feste Ergebnisse: A liefert immer 1, B immer 0; fester Verbrauch. Folge 0 1 0 0, Pseudo-Ertrag 16/5, Anteil 8/15, Regret 14/5."""
    out, record = A.simulate("naiv", HAND, (3,), 1, 1.0, fixed_cost=True, fixed_rewards=(1.0, 0.0), record=True)
    assert record.arms.tolist() == [0, 1, 0, 0]
    assert record.spent.tolist() == [0.75, 1.0, 1.75, 2.5]
    expected = 3 * Fraction(9, 10) + Fraction(1, 2)
    assert expected == Fraction(16, 5)
    assert out[3].yields[0] == pytest.approx(float(expected), abs=1e-12)
    assert float(expected / 6) == pytest.approx(8 / 15) and 6 - expected == Fraction(14, 5)
    # die fünfte Ziehung (wieder A) würde den Vorrat überschreiten: Index-Rechnung bei t = 4 mit n = (3, 1)
    idx_a = 1.0 + math.sqrt(2 * math.log(4) / 3)
    idx_b = 0.0 + math.sqrt(2 * math.log(4) / 1)
    assert idx_a > idx_b and 2.5 + 0.75 > 3


def test_erste_ueberschreitung_zaehlt_nicht():
    out = A.simulate("orakel", HAND, (3,), 1, fixed_cost=True)
    assert out[3].pulls[0].tolist() == [0, 12]          # die 13. Ziehung (3,25 > 3) fehlt, die 12. (genau 3,0) zählt
    out = A.simulate("naiv", V.Instance("x", np.array([0.5]), np.array([0.75])), (1,), 1, fixed_cost=True)
    assert out[1].pulls[0].tolist() == [1]


def test_index_formeln_von_hand():
    inst = V.get("F1")
    n = np.array([[4.0, 2.0, 0.0]])
    s = np.array([[2.0, 1.0, 0.0]])
    v = np.array([[3.0, 0.5, 0.0]])
    t = 6
    r = [math.sqrt(2 * math.log(6) / 4), math.sqrt(2 * math.log(6) / 2)]
    naive = A.index_values("naiv", n, s, v, t, inst, 0.5, 0.5, True)[0]
    assert naive[0] == pytest.approx(0.5 + 0.5 * r[0]) and naive[1] == pytest.approx(0.5 + 0.5 * r[1]) and naive[2] == np.inf
    quot = A.index_values("quot", n, s, v, t, inst, 0.5, 0.5, True)[0]
    assert quot[0] == pytest.approx(min(1, 0.5 + 0.5 * r[0]) / max(0.75 - 0.5 * r[0], 0.05))
    assert quot[1] == pytest.approx(min(1, 0.5 + 0.5 * r[1]) / 0.05)          # 0,25 - 0,5 r < 0: Untergrenze
    quotk = A.index_values("quotk", n, s, v, t, inst, 0.5, 0.5, True)[0]
    assert quotk[0] == pytest.approx(min(1, 0.5 + 0.5 * r[0]) / 0.9)
    free = A.index_values("quotk", n, s, v, t, inst, 1.0, 1.0, False)[0]
    assert free[1] == pytest.approx((0.5 + r[1]) / 0.2) and free[1] > 1 / 0.2


def test_gleichstand_gewinnt_der_kleinste_index():
    assert A.first_max(np.array([[1.0, 2.0, 2.0 - 1e-12], [np.inf, np.inf, 0.0]])).tolist() == [1, 0]
    assert A.first_max(np.array([[2.0 - 1e-6, 2.0]])).tolist() == [1]


def _scalar_run(method, inst, budget, width, seed, run):
    """Unabhängige, langsame Fassung eines Laufs (ohne Blockvorrat, ohne Vektoren)."""
    K = inst.K
    n, s, v = [0] * K, [0.0] * K, [0.0] * K
    spent, yld, t, chosen = 0.0, 0.0, 0, None
    while True:
        if method == "erst":
            if t < C.EXPLORE_N0 * K:
                arm = t % K
            else:
                if chosen is None:
                    values = [(s[a] / n[a]) / max(v[a] / n[a], 0.05) for a in range(K)]
                    chosen = next(a for a in range(K) if values[a] >= max(values) - 1e-9)
                arm = chosen
        else:
            values = []
            for a in range(K):
                if n[a] == 0:
                    values.append(math.inf)
                    continue
                if method == "thompson":
                    u = float(R.uniform(seed, R.STREAM_THOMPSON, run, a, t))
                    values.append(float(R.beta(1 + s[a], 1 + n[a] - s[a], u)) / inst.cost[a])
                    continue
                rad = width * math.sqrt(2 * math.log(max(t, 1)) / n[a])
                up = s[a] / n[a] + rad
                if method == "naiv":
                    values.append(up)
                elif method == "quot":
                    values.append(min(1.0, up) / max(v[a] / n[a] - rad, 0.05))
                else:
                    values.append(min(1.0, up) / inst.cost[a])
            if method == "thompson":
                values = [float(R.beta(1 + s[a], 1 + n[a] - s[a], float(R.uniform(seed, R.STREAM_THOMPSON, run, a, t)))) / inst.cost[a] for a in range(K)]
            arm = next(a for a in range(K) if values[a] >= max(values) - 1e-9)
        cost = float(V.costs(inst, seed, run, arm, n[arm]))
        reward = float(V.rewards(inst, seed, run, arm, n[arm]))
        if spent + cost > budget:
            return yld, n
        spent += cost
        n[arm] += 1
        s[arm] += reward
        v[arm] += cost
        yld += inst.theta[arm]
        t += 1


@pytest.mark.parametrize("method", list(C.METHODS))
def test_vektorisierte_fassung_gleicht_der_skalaren(method):
    inst = V.get("F1")
    out = A.simulate(method, inst, (100,), 3, 0.5, seed=42)[100]
    for run in range(3):
        yld, n = _scalar_run(method, inst, 100, 0.5, 42, run)
        assert out.pulls[run].tolist() == n, (method, run)
        assert out.yields[run] == pytest.approx(yld, abs=1e-9)


def test_blockvorrat_liefert_die_direkten_werte():
    inst = V.get("F2")
    draws = A.Draws(inst, 5, 2)
    rows = np.arange(2)
    for counter in (0, 1, 511, 512, 1500, 1501, 4000):
        cost, reward = draws.get(rows, np.array([0, 3]), np.array([counter, counter + 3]))
        assert cost.tolist() == V.costs(inst, 5, rows, np.array([0, 3]), np.array([counter, counter + 3])).tolist()
        assert reward.tolist() == V.rewards(inst, 5, rows, np.array([0, 3]), np.array([counter, counter + 3])).tolist()


def test_mehrere_budgets_in_einem_lauf_gleichen_getrennten_laeufen():
    inst = V.get("F1")
    both = A.simulate("quot", inst, (50, 150), 20, 0.5, seed=3)
    single = A.simulate("quot", inst, (50,), 20, 0.5, seed=3)
    assert both[50].pulls.tolist() == single[50].pulls.tolist()
    assert np.allclose(both[50].yields, single[50].yields)


def test_orakel_schnell_gleicht_der_schleife():
    inst = V.get("F2")
    fast = A.oracle(inst, (30, 120), 25, seed=9)
    slow = A.simulate("orakel", inst, (30, 120), 25, seed=9)
    for B in (30, 120):
        assert fast[B].pulls.tolist() == slow[B].pulls.tolist()


def test_unbekannter_verbrauch_ohne_breite_gleicht_bekanntem():
    """Fester Verbrauch und Verbrauchsbreite 0: ĉ ist exakt, dann ist jeder Lauf von `quot` gleich dem von `quotk`."""
    inst = V.get("F1")
    known = A.simulate("quotk", inst, (100,), 30, 1.0, fixed_cost=True)[100]
    unknown = A.simulate("quot", inst, (100,), 30, 1.0, fixed_cost=True, cost_width=0.0)[100]
    assert known.pulls.tolist() == unknown.pulls.tolist()
    with_width = A.simulate("quot", inst, (100,), 30, 1.0, fixed_cost=True)[100]
    assert with_width.pulls.tolist() != known.pulls.tolist()


def test_record_passt_zum_ergebnis():
    inst = V.get("F1")
    out, record = A.simulate("quot", inst, (60,), 1, 0.5, seed=4, record=True)
    assert len(record.arms) == out[60].pulls.sum()
    assert np.bincount(record.arms, minlength=3).tolist() == out[60].pulls[0].tolist()
    assert record.spent[-1] <= 60 and record.yields[-1] == pytest.approx(out[60].yields[0])


def test_unbekanntes_verfahren():
    with pytest.raises(ValueError):
        A.simulate("gibtsnicht", V.get("F1"), (10,), 1)
