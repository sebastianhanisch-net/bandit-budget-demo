"""Konstanten: Instanzen, Regler, Verfahren, feste Annahmen, Farben."""

SEED_MAX = 999999
DEFAULT_SEED = 1

# --- Instanzen: (Erfolgswahrscheinlichkeit theta, mittlerer Verbrauch c) je Station; eigene Konstruktion -----------------------------------------
INSTANCES = {
    "F1": ((0.9, 0.5, 0.3), (0.9, 0.2, 0.25)),
    "F2": ((0.9, 0.7, 0.5, 0.4, 0.3), (0.8, 0.5, 0.2, 0.4, 0.25)),
    "N1": ((0.7, 0.5, 0.4), (0.5, 0.5, 0.5)),
    "N2": ((0.9, 0.6, 0.3), (0.3, 0.4, 0.5)),
    "S1": ((0.9, 0.6), (0.7, 0.45)),
}
INSTANCE_NAMES = {
    "F1": "F1: teure gute Station",
    "F2": "F2: fünf Stationen",
    "N1": "N1: gleicher Verbrauch",
    "N2": "N2: gleiche Spitze, anderer Verbrauch",
    "S1": "S1: Quotienten fast gleich",
}
DEFAULT_INSTANCE = "F1"

KAPPA = 10.0            # Konzentration der Beta-Verteilung des Verbrauchs (kein Verfahren kennt sie)
COST_FLOOR = 0.05       # Untergrenze für den geschätzten Verbrauch (Nenner des Quotienten)
EXPLORE_N0 = 20         # erst erkunden: Ziehungen je Station, dann feste Wahl

# --- Regler -------------------------------------------------------------------------------------------------------------------------------------
B_OPTIONS = (100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000)
DEFAULT_B = 1000
WIDTHS = (1.0, 0.5, 0.25, 0.125)
DEFAULT_WIDTH = 0.5

# --- Verfahren ----------------------------------------------------------------------------------------------------------------------------------
METHODS = ("naiv", "quot", "quotk", "thompson", "erst")
METHOD_NAMES = {
    "naiv": "Naiv: UCB1 je Ziehung",
    "quot": "Quotient, Verbrauch unbekannt",
    "quotk": "Quotient, Verbrauch bekannt",
    "thompson": "Thompson-Quotient, Verbrauch bekannt (eigene Umsetzung)",
    "erst": "Erst erkunden, dann feste Wahl (Verbrauch unbekannt)",
}
METHOD_SHORT = {"naiv": "Naiv", "quot": "Quotient (unbekannt)", "quotk": "Quotient (bekannt)", "thompson": "Thompson-Quotient", "erst": "Erst erkunden"}
WIDTH_METHODS = ("naiv", "quot", "quotk")       # nur diese haben eine Breite
DEFAULT_METHOD = "naiv"

# --- Vorgerechnete Tabelle (tools/bbu_tabellen.py) -------------------------------------------------------------------------------------------------
TABLE_SEED = 20261216
TABLE_RUNS = 300
TABLE_BUDGETS = (100, 300, 1000, 3000, 10000)
TABLE_LONG_BUDGETS = TABLE_BUDGETS + (30000, 100000)      # nur S1, Experiment zur Kappung
CAP_WIDTHS = (1.0, 0.5)                                    # Breiten des Kappungs-Experiments (0,5 ist die Voreinstellung)
SLOPE_BUDGETS = (300, 1000, 3000, 10000)

# --- Verdikt (Regel V9a aus dem Plan) ---------------------------------------------------------------------------------------------------------------
LINEAR_MIN = 0.9
SUBLINEAR_MAX = 0.7
SIGNIFICANT_CELLS_MIN = 3       # so viele der vier Zellen müssen zählen
MIN_REGRET_CELL = 1.0           # eine Zelle zählt nur, wenn ihr Regret über 2 Standardfehlern liegt und mindestens 1 Erfolg beträgt
SHARE_TIE = 0.005               # Anteile am Orakel, die näher beieinander liegen, gelten als gleichauf

PRESETS = {
    "F1: teure gute Station": {"inst": "F1", "budget": 1000, "width": 0.5, "method": "naiv", "seed": 1},
    "F2: fünf Stationen": {"inst": "F2", "budget": 1000, "width": 0.5, "method": "quot", "seed": 1},
    "N1: gleicher Verbrauch": {"inst": "N1", "budget": 1000, "width": 0.5, "method": "quot", "seed": 1},
    "S1: fast gleich": {"inst": "S1", "budget": 10000, "width": 1.0, "method": "quotk", "seed": 1},
}
PRESET_HELP = {
    "F1: teure gute Station": "Die Station mit dem höchsten Ertrag je Ziehung verbraucht am meisten: naiv und Quotient ziehen verschiedene Stationen.",
    "F2: fünf Stationen": "Fünf Stationen, wieder verschiedene Spitzen; hier schätzt der Quotient den Verbrauch selbst.",
    "N1: gleicher Verbrauch": "Alle Stationen verbrauchen im Mittel gleich viel: beide Rangfolgen haben dieselbe Spitze.",
    "S1: fast gleich": "Die Quotienten liegen dicht beieinander (1,29 gegen 1,33): langer Horizont, Verbrauch bekannt.",
}

# --- Farben ---------------------------------------------------------------------------------------------------------------------------------------
METHOD_COLORS = {"naiv": "#d62728", "quot": "#1f77b4", "quotk": "#2ca02c", "thompson": "#9467bd", "erst": "#ff7f0e", "orakel": "#7f7f7f"}
ARM_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b")
ARM_NAMES = ("Station A", "Station B", "Station C", "Station D", "Station E")
