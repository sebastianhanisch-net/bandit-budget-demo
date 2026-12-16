"""Das Vehikel: Ladestationen mit begrenztem Vorrat (Kopie der Ladestationen aus bandit-demo, erweitert um den Verbrauch).

Jede Ziehung an Station a bringt mit Wahrscheinlichkeit theta_a eine kurze Ladezeit (Ertrag 1, sonst 0, wie `bd_bandit.pull`) und verbraucht eine zufällige Menge
Akkuladung oder Lagerbestand: Beta mit Mittel c_a und Konzentration KAPPA. Das Spiel endet, sobald die nächste Ziehung das Budget B überschreiten würde; diese letzte
Ziehung zählt nicht (Slivkins, Introduction to Multi-Armed Bandits, Abschnitt 10.1: bewertet wird die Gesamtbelohnung ohne die letzte Runde)."""

from dataclasses import dataclass

import numpy as np

import bbu_constants as C
import bbu_rng as R


@dataclass(frozen=True)
class Instance:
    name: str
    theta: np.ndarray       # Erfolgswahrscheinlichkeit je Station
    cost: np.ndarray        # mittlerer Verbrauch je Station

    @property
    def K(self) -> int:
        return len(self.theta)

    @property
    def ratio(self) -> np.ndarray:
        """Ertrag je Verbrauch."""
        return self.theta / self.cost

    @property
    def best_draw(self) -> int:
        """Station mit dem höchsten Ertrag je Ziehung (kleinster Index bei Gleichstand)."""
        return int(np.argmax(self.theta))

    @property
    def best_ratio(self) -> int:
        """Station mit dem höchsten Ertrag je Verbrauch (das Orakel)."""
        return int(np.argmax(self.ratio))


def get(name: str) -> Instance:
    theta, cost = C.INSTANCES[name]
    return Instance(name, np.asarray(theta, dtype=float), np.asarray(cost, dtype=float))


def costs(inst: Instance, seed: int, run, arm, counter) -> np.ndarray:
    """Verbrauch der (counter+1)-ten Ziehung an Station `arm` im Lauf `run` (vektorisiert)."""
    mean = inst.cost[arm]
    return R.beta(C.KAPPA * mean, C.KAPPA * (1.0 - mean), R.uniform(seed, R.STREAM_COST, run, arm, counter))


def rewards(inst: Instance, seed: int, run, arm, counter) -> np.ndarray:
    """Ertrag 0 oder 1 der (counter+1)-ten Ziehung."""
    return (R.uniform(seed, R.STREAM_REWARD, run, arm, counter) < inst.theta[arm]).astype(float)


def lp_value(inst: Instance, budget: float) -> float:
    """LP-Wert ohne Zeitgrenze und mit einer Ressource: Budget mal bester Quotient (Erwartungswert; Claim 10.5 bei Slivkins)."""
    return float(budget * inst.ratio.max())


def lp_fixed_arm(theta, cost, budget: float, horizon: int) -> tuple:
    """Zwei bindende Größen (Vorrat B und Zeit T): bester fester Arm. Rückgabe: (Ertrag, Arm)."""
    values = [t * min(horizon, budget / c) for t, c in zip(theta, cost)]
    best = int(np.argmax(values))
    return float(values[best]), best


def lp_mixture(theta, cost, budget: float, horizon: int) -> tuple:
    """Bestes Verhältnis zweier Arme (Mischung, Anteil p an Arm 0) bei Vorrat B und Zeit T, exakt: das Optimum liegt an einem der
    Randpunkte oder an dem Punkt, an dem Zeit und Vorrat gleichzeitig ausgehen. Rückgabe: (Ertrag, p)."""
    (t0, t1), (c0, c1) = theta, cost
    candidates = {0.0, 1.0}
    if c0 != c1:
        p = (budget / horizon - c1) / (c0 - c1)          # mittlerer Verbrauch = B/T
        if 0.0 < p < 1.0:
            candidates.add(p)

    def value(p):
        yld, use = p * t0 + (1 - p) * t1, p * c0 + (1 - p) * c1
        return yld * min(horizon, budget / use)

    best = max(sorted(candidates), key=value)
    return float(value(best)), float(best)
