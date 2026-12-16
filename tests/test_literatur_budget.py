"""Gelesene Aussage: Slivkins, Introduction to Multi-Armed Bandits (arXiv 1904.07272v8), Claim 10.5 mit Abschnitt 10.5.

T · OPT_LP ist eine Obergrenze für den ERWARTETEN Ertrag jeder Regel (Aussage über Erwartungswerte, nicht je Lauf); bei einer begrenzten Ressource ohne Zeitgrenze ist
OPT_LP = B · max θ/c. Die Mittel über viele Läufe liegen deshalb höchstens um den Monte-Carlo-Fehler darüber; einzelne Läufe dürfen darüber liegen."""

import numpy as np
import pytest

import bbu_algorithms as A
import bbu_constants as C
import bbu_vehicle as V


@pytest.mark.parametrize("method", list(C.METHODS))
@pytest.mark.parametrize("name", ["F1", "S1"])
def test_claim_10_5_im_mittel(method, name):
    inst = V.get(name)
    y = A.simulate(method, inst, (300,), 100, 0.5, seed=77)[300].yields
    assert y.mean() <= V.lp_value(inst, 300) + 3 * y.std(ddof=1) / np.sqrt(len(y))
