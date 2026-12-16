"""Auswertung: Rangfolgen, Wachstumsverdikt und die Verdikttexte (reine Funktionen auf Instanz, Tabelle und Läufen)."""

import numpy as np

import bbu_constants as C
import bbu_tables as T
import bbu_vehicle as V

GROWTH_LINEAR, GROWTH_SUB, GROWTH_UNCLEAR = "linear", "unterlinear", "unklar"


# --- Zahlen ----------------------------------------------------------------------------------------------------------------------------------------

def zahl(x: float, digits: int = 2) -> str:
    """Zahl mit Komma; -0,0 wird zu 0,0."""
    text = f"{x:.{digits}f}"
    if text.startswith("-") and float(text) == 0.0:
        text = text[1:]
    return text.replace(".", ",")


def ganz(x: float) -> str:
    """Ganze Zahl mit Punkt als Tausendertrennung."""
    return f"{int(round(x)):,}".replace(",", ".")


def prozent(share: float, digits: int = 1) -> str:
    return f"{zahl(100.0 * share, digits)} %"


# --- Rangfolgen ------------------------------------------------------------------------------------------------------------------------------------

def rankings(inst: V.Instance) -> tuple:
    """(Reihenfolge nach Ertrag je Ziehung, Reihenfolge nach Ertrag je Verbrauch), jeweils beste zuerst."""
    by_draw = [int(i) for i in np.argsort(-inst.theta, kind="stable")]
    by_ratio = [int(i) for i in np.argsort(-inst.ratio, kind="stable")]
    return by_draw, by_ratio


def diverges(inst: V.Instance) -> bool:
    """Ordnen beide Rangfolgen verschiedene Stationen an die Spitze?"""
    return inst.best_draw != inst.best_ratio


def fixed_share(inst: V.Instance) -> float:
    """Anteil am Orakel (im Erwartungswert, großes B), wenn man immer die Station mit dem höchsten Ertrag je Ziehung zieht."""
    return float(inst.ratio[inst.best_draw] / inst.ratio.max())


def verdict_rankings(table: dict, inst: V.Instance, width: float, budget: int) -> tuple:
    a, b = C.ARM_NAMES[inst.best_draw], C.ARM_NAMES[inst.best_ratio]
    if diverges(inst):
        return ("warning", f"**Die Rangfolgen laufen auseinander.** Den höchsten Ertrag je Ziehung hat **{a}**, den höchsten Ertrag je Einheit Verbrauch **{b}**. "
                f"Wer immer {a} zieht, kommt auf etwa **{prozent(fixed_share(inst))}** dessen, was mit {b} möglich ist (Verhältnis der beiden Quotienten, für große Budgets).")
    other = T.get(table, inst.name, "naiv", width, budget)["other"]
    head = f"**Beide Rangfolgen haben dieselbe Spitze: {a}.** Die beste Station ist dieselbe; ob ein Verfahren sie findet, hängt an der Breite. "
    where = f"Bei Breite {width_text(width)} und Budget {ganz(budget)}"
    if other == 0.0:
        return ("info", head + f"{where} zieht das naive UCB1 in keinem der {C.TABLE_RUNS} Läufe am häufigsten eine andere Station.")
    return ("info", head + f"{where} zieht das naive UCB1 in **{prozent(other)}** der {C.TABLE_RUNS} Läufe am häufigsten eine andere Station.")


# --- Ein Lauf ------------------------------------------------------------------------------------------------------------------------------------

def verdict_run(inst: V.Instance, method: str, budget: int, yields: float, oracle_yields: float, pulls) -> tuple:
    """Verdikt zum Einzellauf: Anteil am Orakel dieses Laufs und die meistgezogene Station."""
    name = C.METHOD_SHORT[method]
    top = int(np.argmax(pulls))
    share = yields / oracle_yields
    head = (f"In diesem Lauf (Budget {ganz(budget)}) erreicht **{name}** einen Pseudo-Ertrag von {zahl(yields, 1)}, das Orakel {zahl(oracle_yields, 1)} "
            f"(**{prozent(share)}**). Am häufigsten gezogen: **{C.ARM_NAMES[top]}** ({ganz(pulls[top])} von {ganz(sum(pulls))} Ziehungen).")
    if share > 1.0 + 1e-12:
        head += " Mehr als das Orakel ist in einem einzelnen Lauf möglich, weil die Verbräuche zufällig sind."
    if top != inst.best_ratio:
        return ("warning", head + f" Das ist nicht die Station mit dem besten Ertrag je Verbrauch ({C.ARM_NAMES[inst.best_ratio]}).")
    return ("success" if share >= 0.9 else "info", head + " Das ist die Station mit dem besten Ertrag je Verbrauch.")


# --- Wachstum ------------------------------------------------------------------------------------------------------------------------------------

def loglog_slope(xs, ys) -> float:
    return float(np.polyfit(np.log(np.asarray(xs, dtype=float)), np.log(np.asarray(ys, dtype=float)), 1)[0])


def counts(regret: float, se: float) -> bool:
    """Zählt eine Zelle? Regret über 2 Standardfehlern und mindestens MIN_REGRET_CELL: ein Bruchteil eines Erfolgs (etwa 0,05) hat keine sinnvolle Steigung."""
    return regret > 2.0 * se and regret >= C.MIN_REGRET_CELL


def classify(slope: float) -> str:
    if slope >= C.LINEAR_MIN:
        return GROWTH_LINEAR
    if slope <= C.SUBLINEAR_MAX:
        return GROWTH_SUB
    return GROWTH_UNCLEAR


def growth(budgets, regrets, ses) -> tuple:
    """Regel V9a: Steigung von log Regret gegen log B über die zählenden Zellen (siehe `counts`).

    „linear“ bzw. „unterlinear“ gilt nur, wenn auch die Steigung des letzten Abschnitts (zwischen den beiden größten zählenden Budgets) in dasselbe Band fällt;
    fällt die Kurve noch ab (etwa im Anlauf durch die Kappung), ist das Urteil „unklar“. Unter SIGNIFICANT_CELLS_MIN zählenden Zellen ist es ebenfalls „unklar“.
    Rückgabe: (Urteil, Gesamtsteigung oder None, Zahl der zählenden Zellen, Steigung des letzten Abschnitts oder None)."""
    ok = [(b, r) for b, r, s in zip(budgets, regrets, ses) if counts(r, s)]
    if len(ok) < C.SIGNIFICANT_CELLS_MIN:
        return GROWTH_UNCLEAR, None, len(ok), None
    slope = loglog_slope([b for b, _ in ok], [r for _, r in ok])
    last = loglog_slope([b for b, _ in ok[-2:]], [r for _, r in ok[-2:]])
    verdict = classify(slope) if classify(last) == classify(slope) else GROWTH_UNCLEAR
    return verdict, slope, len(ok), last


def growth_of(table: dict, name: str, method: str, width: float) -> tuple:
    cells = [T.get(table, name, method, width, b) for b in C.SLOPE_BUDGETS]
    return growth(C.SLOPE_BUDGETS, [c["regret"] for c in cells], [c["se"] for c in cells])


def growth_text(verdict: str, slope, n_ok: int, last) -> str:
    if slope is None:
        return f"unklar ({n_ok} von {len(C.SLOPE_BUDGETS)} Zellen zählen)"
    if verdict == GROWTH_UNCLEAR:
        return f"unklar (gesamt {zahl(slope)}, letzter Abschnitt {zahl(last)})"
    return f"{verdict} (Steigung {zahl(slope)})"


# --- Vergleich bei einem Budget -----------------------------------------------------------------------------------------------------------------

def leader(share_a: float, share_b: float) -> int:
    """+1: a vorn, -1: b vorn, 0: gleichauf (Abstand höchstens SHARE_TIE)."""
    if share_a - share_b > C.SHARE_TIE:
        return 1
    if share_b - share_a > C.SHARE_TIE:
        return -1
    return 0


def verdict_compare(table: dict, inst: V.Instance, width: float, budget: int) -> tuple:
    """Naiv gegen den Quotienten mit unbekanntem Verbrauch bei gleicher Breite."""
    a = T.get(table, inst.name, "naiv", width, budget)["share"]
    b = T.get(table, inst.name, "quot", width, budget)["share"]
    head = (f"Bei Budget {ganz(budget)} und Breite {zahl(width, 3).rstrip('0').rstrip(',')} erreicht naiv {prozent(a)} des Orakels, "
            f"der Quotient mit unbekanntem Verbrauch {prozent(b)} (Mittel über {C.TABLE_RUNS} Läufe).")
    lead = leader(a, b)
    if diverges(inst):
        if lead < 0:
            return ("success", head + " Die Rangfolgen laufen auseinander, und das Verhältnis-Verfahren liegt vorn.")
        if lead > 0:
            return ("warning", head + " Die Rangfolgen laufen auseinander, und trotzdem liegt naiv hier vorn.")
        return ("info", head + " Beide liegen hier gleichauf.")
    if lead > 0:
        return ("info", head + " Die Spitzen beider Rangfolgen stimmen überein; hier liegt naiv vorn.")
    if lead < 0:
        return ("success", head + " Die Spitzen beider Rangfolgen stimmen überein, und trotzdem liegt das Verhältnis-Verfahren vorn.")
    return ("info", head + " Die Spitzen beider Rangfolgen stimmen überein; beide liegen gleichauf.")


# --- Breite ----------------------------------------------------------------------------------------------------------------------------------------

def width_text(width: float) -> str:
    return f"{width:g}".replace(".", ",")


def sweep_leaders(table: dict, name: str, budget: int) -> dict:
    """Je Breite: +1 naiv vorn, -1 Quotient (unbekannt) vorn, 0 gleichauf."""
    return {w: leader(T.get(table, name, "naiv", w, budget)["share"], T.get(table, name, "quot", w, budget)["share"]) for w in C.WIDTHS}


def verdict_sweep(table: dict, inst: V.Instance, budget: int) -> tuple:
    lead = sweep_leaders(table, inst.name, budget)
    groups = {1: "naiv vorn", -1: "der Quotient vorn", 0: "gleichauf"}
    parts = []
    for key, label in groups.items():
        widths = [width_text(w) for w, v in lead.items() if v == key]
        if widths:
            parts.append(f"{label} bei Breite {', '.join(widths)}")
    text = f"Bei Budget {ganz(budget)} und gleicher Breite für beide: " + "; ".join(parts) + "."
    if len(set(lead.values())) == 1:
        return ("success" if lead[C.WIDTHS[0]] < 0 else "info", text + " Die Breite ändert nicht, wer vorn liegt.")
    return ("warning", text + " Wer vorn liegt, hängt an der Breite; ein Vergleich, der nur eines der beiden Verfahren abstimmt, wäre irreführend.")


def unknown_cost_ratio(table: dict, name: str, width: float, budget: int):
    """Regret(Verbrauch unbekannt) / Regret(bekannt), nur wenn beide Zellen zählen (siehe `counts`); sonst None."""
    a, b = T.get(table, name, "quot", width, budget), T.get(table, name, "quotk", width, budget)
    if not (counts(a["regret"], a["se"]) and counts(b["regret"], b["se"])):
        return None
    return a["regret"] / b["regret"]


# --- Erst erkunden --------------------------------------------------------------------------------------------------------------------------------

def verdict_explore(table: dict, inst: V.Instance) -> tuple:
    wrong = T.get(table, inst.name, "erst", C.DEFAULT_WIDTH, max(C.TABLE_BUDGETS))["wrong"]
    head = f"Nach {C.EXPLORE_N0} Ziehungen je Station legt sich das Verfahren in **{prozent(wrong)}** der {C.TABLE_RUNS} Läufe auf eine andere als die beste Station fest."
    if wrong == 0.0:
        return ("success", head + " In diesen Läufen nie; das heißt nicht, dass es unmöglich ist.")
    return ("warning", head + " Diese Läufe verlieren bei jedem weiteren Budget denselben Anteil; der Regret wächst dort linear, auch wenn das Mittel flacher aussieht.")


# --- Kappung -----------------------------------------------------------------------------------------------------------------------------------------

def cap_rows(table: dict, name: str = "S1", width: float = 1.0) -> list:
    rows = []
    cells = table["cap"][name][f"{width:g}"]
    for budget in table["meta"]["long_budgets"]:
        with_cap, without = cells["mit Kappung"][str(budget)], cells["ohne Kappung"][str(budget)]
        rows.append({"budget": budget, "arm_cap": with_cap["pulls"][0], "regret_cap": with_cap["regret"], "se_cap": with_cap["se"],
                     "arm_free": without["pulls"][0], "regret_free": without["regret"], "se_free": without["se"]})
    return rows


def section_slopes(rows: list, key: str, budgets) -> list:
    """Steigung von log Regret gegen log B je Abschnitt zwischen aufeinanderfolgenden Budgets."""
    r = {row["budget"]: row[key] for row in rows}
    return [loglog_slope((a, b), (r[a], r[b])) for a, b in zip(budgets, budgets[1:])]


def verdict_cap(table: dict, name: str = "S1") -> tuple:
    """Kappung bei Breite 1: bis wohin bleibt der Regret unter 1, ab wann gleichen sich beide; bei der Voreinstellung 0,5: wie die Abschnittssteigungen fallen."""
    rows = cap_rows(table, name, 1.0)
    same = [r["budget"] for r in rows if abs(r["regret_cap"] - r["regret_free"]) <= 1.0]
    small = [r["budget"] for r in rows if r["regret_cap"] < 1.0]
    head = []
    if small:
        head.append(f"Breite 1: bis B = {ganz(max(small))} liegt der Regret mit Kappung unter 1 (Station A wird nur einmal gezogen), danach steigt er.")
    if same:
        head.append(f"Ab B = {ganz(min(same))} sind die Regrets mit und ohne Kappung gleich (Abstand höchstens 1).")
    half = cap_rows(table, name, 0.5)
    slopes = section_slopes(half, "regret_cap", (300, 1000, 3000, 10000, 30000))
    head.append("Breite 0,5 (Voreinstellung): die Steigung mit Kappung fällt von Abschnitt zu Abschnitt (300 bis 30 000: " + " / ".join(zahl(v) for v in slopes)
                + "), deshalb ist das Urteil dort „unklar“.")
    head.append("Die Steigung eines einzelnen Abschnitts ist hier kein Maß für das Wachstum auf lange Sicht.")
    return ("info", " ".join(head))
