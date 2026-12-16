"""Die vorgerechnete Tabelle (bbu_tabelle.json): Berechnung je Zelle (von tools/bbu_tabellen.py und den Tests benutzt) und Zugriff.

Jede Zelle gilt für (Instanz, Verfahren, Breite) und enthält je Budget B die Mittelwerte über TABLE_RUNS gekoppelte Läufe: Pseudo-Ertrag, Anteil am Orakel,
Regret = Orakel - Verfahren je Lauf gepaart (Mittel und Standardfehler) und die Ziehungen je Station. Verfahren ohne Breite stehen unter dem Schlüssel "-"."""

import json
from pathlib import Path

import numpy as np

import bbu_algorithms as A
import bbu_constants as C
import bbu_vehicle as V

PATH = Path(__file__).resolve().parent / "bbu_tabelle.json"
NO_WIDTH = "-"
CAP_METHODS = ("mit Kappung", "ohne Kappung")


def width_key(method: str, width) -> str:
    return f"{float(width):g}" if method in C.WIDTH_METHODS else NO_WIDTH


def stats(oracle: A.Outcome, outcome: A.Outcome, best: int) -> dict:
    """Mittelwerte einer Zelle; `oracle` und `outcome` gehören zu denselben Läufen (gepaart). `best` ist die Station mit dem besten Ertrag je Verbrauch;
    "other" ist der Anteil der Läufe, deren meistgezogene Station eine andere ist."""
    diff = oracle.yields - outcome.yields
    runs = len(diff)
    return {
        "yield": float(outcome.yields.mean()),
        "oracle": float(oracle.yields.mean()),
        "share": float(outcome.yields.mean() / oracle.yields.mean()),
        "regret": float(diff.mean()),
        "se": float(diff.std(ddof=1) / np.sqrt(runs)) if runs > 1 else 0.0,
        "pulls": [float(x) for x in outcome.pulls.mean(axis=0)],
        "other": float(np.mean(np.argmax(outcome.pulls, axis=1) != best)),
    }


def wrong_choice(inst: V.Instance, outcome: A.Outcome) -> float:
    """`erst`: Anteil der Läufe, die nach dem Erkunden auf einer anderen als der besten Station (Ertrag je Verbrauch) festliegen.

    Alle Ziehungen nach den 20 je Station gehen an eine Station; sie ist die mit den meisten Ziehungen."""
    extra = outcome.pulls - C.EXPLORE_N0
    return float(np.mean(np.argmax(extra, axis=1) != inst.best_ratio))


def cell(name: str, method: str, width, budgets=C.TABLE_BUDGETS, runs: int = C.TABLE_RUNS, seed: int = C.TABLE_SEED, oracle=None) -> dict:
    """Eine Zelle neu rechnen: {str(B): stats}; bei `erst` zusätzlich "wrong" je B."""
    inst = V.get(name)
    oracle = oracle or A.oracle(inst, budgets, runs, seed)
    out = A.simulate(method, inst, budgets, runs, width if method in C.WIDTH_METHODS else C.DEFAULT_WIDTH, seed)
    res = {str(B): stats(oracle[B], out[B], inst.best_ratio) for B in sorted(budgets)}
    if method == "erst":
        for B in budgets:
            res[str(B)]["wrong"] = wrong_choice(inst, out[B])
    return res


def cap_cell(name: str, cap: bool, budgets, width: float = 1.0, runs: int = C.TABLE_RUNS, seed: int = C.TABLE_SEED) -> dict:
    """Experiment zur Kappung: `quotk` mit und ohne min(1, UCB); je B: Regret, Standardfehler, Ziehungen der Station A."""
    inst = V.get(name)
    oracle = A.oracle(inst, budgets, runs, seed)
    out = A.simulate("quotk", inst, budgets, runs, width, seed, cap=cap)
    return {str(B): stats(oracle[B], out[B], inst.best_ratio) for B in sorted(budgets)}


def load(path: Path = PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def get(table: dict, name: str, method: str, width, budget: int) -> dict:
    return table["cells"][name][method][width_key(method, width)][str(budget)]
