"""Bandits mit Budget: Ertrag je Ziehung oder je Verbrauch? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Achtes Stück der Reihe „Bandits: Entscheiden, während man lernt“. Jede Ladung an einer Station verbraucht Akkuladung oder Lagerbestand, und der Vorrat ist begrenzt.
Ein UCB1, das den Ertrag je Ziehung maximiert, wird mit Verfahren verglichen, die den Ertrag je Verbrauch maximieren.

Lauffähig mit: streamlit run app.py
"""

import streamlit as st

import bbu_algorithms as A
import bbu_constants as C
import bbu_evaluation as ev
import bbu_tables as T
import bbu_vehicle as V
from bbu_layout import dunkles_design, kopf_css
from bbu_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    normalize_session_state,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from bbu_visualization import build_arms, build_run_path, build_run_yield, build_shares, build_width

st.set_page_config(page_title="Bandits mit Budget – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False)
def _table():
    return T.load()


@st.cache_data(show_spinner=False, max_entries=16)
def _run(name, method, budget, width, seed):
    """Ein Lauf des gewählten Verfahrens und derselbe Lauf des Orakels (gleiche Zufallszahlen je Station und Ziehung)."""
    inst = V.get(name)
    out, record = A.simulate(method, inst, (budget,), 1, width, seed, record=True)
    oracle = A.oracle(inst, (budget,), 1, seed)
    return float(out[budget].yields[0]), float(oracle[budget].yields[0]), [int(x) for x in out[budget].pulls[0]], record


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in bbu_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🔋 Bandits mit Budget: Ertrag je Ziehung oder je Verbrauch?")
st.markdown(
    """
Ein Lagerroboter wählt immer wieder eine **Ladestation**. Jede Ladung bringt mit unbekannter Wahrscheinlichkeit einen **Erfolg** (kurze Ladezeit) und verbraucht
eine zufällige Menge **Akkuladung oder Lagerbestand**. Ist der Vorrat aufgebraucht, ist Schluss. Die Frage ist: **Was passiert, wenn ein Verfahren nur auf den Ertrag
je Ladung schaut und nicht auf den Ertrag je verbrauchter Einheit?** Verglichen werden ein naives UCB1, Verfahren, die den **Quotienten** maximieren, und das
**Orakel**, das die Station mit dem besten Quotienten kennt.

Weiter unten: die **zwei Rangfolgen**, **ein Lauf**, **300 feste Läufe**, die **Breite** der Vertrauensbereiche, **erst erkunden**, die **Kappung**, ein
**🧮 Beispiel von Hand**, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/bandit-budget-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Lagerroboter wählt immer wieder eine **Ladestation**. Jede Ladung gelingt oder nicht und verbraucht etwas aus einem begrenzten **Vorrat**. Ist der Vorrat leer, ist Schluss.

Wer nur fragt, welche Station je Ladung am häufigsten gelingt, übersieht den Verbrauch. Entscheidend ist, was eine Station **je verbrauchter Einheit** bringt. Ist die beste Station je Ladung zugleich die beste je Verbrauch, kostet es in den meisten Messungen nichts, den Verbrauch zu übersehen. Die Demo zeigt beide Rangfolgen nebeneinander und lässt Verfahren, die auf die eine oder die andere schauen, gegen jemanden antreten, der alle Werte kennt.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/bandit-budget-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        """
1. **Welt:** Jede Station a hat eine Erfolgswahrscheinlichkeit θ und einen mittleren Verbrauch c. Der tatsächliche Verbrauch schwankt (Beta-Verteilung um c). Die Instanzen sind eigene Konstruktionen.
2. **Regel:** Gezogen wird, solange der Vorrat reicht; die erste Ladung, die ihn überschreiten würde, zählt nicht. Gewertet wird der **Pseudo-Ertrag** (die Summe der θ der gewählten Stationen).
3. **Orakel:** kennt θ und c und zieht immer die Station mit dem größten θ/c. Der **Regret** ist sein Pseudo-Ertrag minus den des Verfahrens.
4. **Verfahren:** UCB1 je Ziehung (naiv), der Quotienten-UCB mit geschätztem oder bekanntem Verbrauch, ein Thompson-Quotient (eigene Umsetzung) und „erst erkunden, dann feste Wahl“.
5. **Gleiche Bedingungen:** Naiv und die Quotienten haben dieselbe **Breite** ihrer Vertrauensbereiche; die j-te Ladung an einer Station bringt in jedem Verfahren dasselbe Ergebnis und denselben Verbrauch.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()
normalize_session_state()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    name = st.selectbox("Instanz", options=list(C.INSTANCES), format_func=lambda i: C.INSTANCE_NAMES[i], key="inst_select",
                        help="Die Stationen mit Erfolgswahrscheinlichkeit θ und mittlerem Verbrauch c.")
    budget = st.select_slider("Budget B (Vorrat)", options=list(C.B_OPTIONS), format_func=ev.ganz, key="budget_slider",
                              help="So viel darf insgesamt verbraucht werden. Ein größeres Budget heißt mehr Ladungen und mehr Zeit zum Lernen.")
    width = st.select_slider("Breite der Vertrauensbereiche", options=sorted(C.WIDTHS), format_func=ev.width_text, key="width_slider",
                             help="Faktor vor dem Radius √(2 ln t / n). Wirkt auf das naive Verfahren und beide Quotienten gleich; Thompson und „erst erkunden“ haben keinen Radius.")
    st.header("🎲 Ein Lauf")
    method = st.selectbox("Verfahren", options=list(C.METHODS), format_func=lambda m: C.METHOD_NAMES[m], key="method_select",
                          help="Nur für den Einzellauf; die Tabellen weiter unten zeigen alle Verfahren.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neuer Lauf", width="stretch", on_click=randomize_seed)

sync_query_params({"inst_select": name, "budget_slider": int(budget), "width_slider": float(width), "method_select": method, "seed_input": int(seed)})

table = _table()
inst = V.get(name)
budget, width, seed = int(budget), float(width), int(seed)
table_budget = min(C.TABLE_BUDGETS, key=lambda b: (abs(b - budget), b))      # Tabellen gibt es nur für diese Budgets

# --- 1. Zwei Rangfolgen ----------------------------------------------------------------------------------------------------------------------------

st.markdown("## 1️⃣ Ertrag je Ziehung gegen Ertrag je Verbrauch")
c1, c2 = st.columns([3, 2])
with c1:
    st.plotly_chart(build_arms(inst), width="stretch", key="arms_chart")
with c2:
    by_draw, by_ratio = ev.rankings(inst)
    st.dataframe(
        [{"Station": C.ARM_NAMES[i], "θ (je Ziehung)": ev.zahl(float(inst.theta[i])), "c (Verbrauch)": ev.zahl(float(inst.cost[i])),
          "θ/c (je Verbrauch)": ev.zahl(float(inst.ratio[i])), "Rang je Ziehung": by_draw.index(i) + 1, "Rang je Verbrauch": by_ratio.index(i) + 1}
         for i in range(inst.K)],
        hide_index=True, width="stretch",
    )
    st.metric(f"LP-Wert bei Budget {ev.ganz(budget)}", ev.ganz(V.lp_value(inst, budget)), delta=f"Budget mal bestes θ/c = {ev.zahl(float(inst.ratio.max()))}", delta_color="off")
kind, text = ev.verdict_rankings(table, inst, width, table_budget)
getattr(st, kind)(text)

st.markdown("---")

# --- 2. Ein Lauf -----------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 2️⃣ Ein Lauf")
with st.spinner("Rechne den Lauf ..."):
    yields, oracle_yields, pulls, record = _run(name, method, budget, width if method in C.WIDTH_METHODS else C.DEFAULT_WIDTH, seed)
note = "" if method in C.WIDTH_METHODS else " Dieses Verfahren hat keinen Vertrauensradius; die Breite ändert den Lauf nicht."
st.caption(f"**{C.METHOD_NAMES[method]}**, Instanz {name}, Budget {ev.ganz(budget)}, Zufalls-Seed {seed}: {ev.ganz(len(record.arms))} gewertete Ziehungen.{note}")
m1, m2, m3 = st.columns(3)
m1.metric("Pseudo-Ertrag", ev.zahl(yields, 1), delta=f"Orakel {ev.zahl(oracle_yields, 1)}", delta_color="off")
m2.metric("Anteil am Orakel", ev.prozent(yields / oracle_yields))
m3.metric("Regret dieses Laufs", ev.zahl(oracle_yields - yields, 1))
st.plotly_chart(build_run_path(record, inst, budget), width="stretch", key="path_chart")
st.plotly_chart(build_run_yield(record, inst, method), width="stretch", key="yield_chart")
st.dataframe([{"Station": C.ARM_NAMES[i], "Ziehungen": ev.ganz(pulls[i]), "Anteil": ev.prozent(pulls[i] / max(sum(pulls), 1))} for i in range(inst.K)], hide_index=True, width="stretch")
kind, text = ev.verdict_run(inst, method, budget, yields, oracle_yields, pulls)
getattr(st, kind)(text)

st.markdown("---")

# --- 3. Viele Läufe ----------------------------------------------------------------------------------------------------------------------------------

st.markdown(f"## 3️⃣ {C.TABLE_RUNS} feste Läufe")
shown = f"B = {ev.ganz(budget)}" if budget == table_budget else f"B = {ev.ganz(table_budget)} (nächster vorgerechneter Wert zu {ev.ganz(budget)})"
st.caption(
    f"Vorgerechnet mit {C.TABLE_RUNS} gekoppelten Läufen je Verfahren (`tools/bbu_tabellen.py`) für B = " + ", ".join(ev.ganz(b) for b in C.TABLE_BUDGETS)
    + f". Gezeigt: {shown}, Breite {ev.width_text(width)}. „Wachstum“ ist die Steigung von log Regret gegen log B über B = "
    + ", ".join(ev.ganz(b) for b in C.SLOPE_BUDGETS) + f": ab {ev.zahl(C.LINEAR_MIN, 1)} linear, bis {ev.zahl(C.SUBLINEAR_MAX, 1)} unterlinear, dazwischen unklar. "
    "Eine Zelle zählt nur, wenn ihr Regret über 2 Standardfehlern liegt und mindestens 1 Erfolg beträgt; unter 3 Zellen bleibt das Urteil unklar. "
    "„linear“ oder „unterlinear“ gilt nur, wenn auch der letzte Abschnitt (zwischen den beiden größten zählenden Budgets) in dasselbe Band fällt."
)
rows = []
for m in C.METHODS:
    cell = T.get(table, name, m, width, table_budget)
    rows.append({"Verfahren": C.METHOD_SHORT[m], "Anteil am Orakel": ev.prozent(cell["share"]), "Regret": f"{ev.zahl(cell['regret'], 1)} ± {ev.zahl(cell['se'], 1)}",
                 "Wachstum": ev.growth_text(*ev.growth_of(table, name, m, width))})
st.dataframe(rows, hide_index=True, width="stretch")
st.plotly_chart(build_shares(table, name, width, table_budget), width="stretch", key="shares_chart")
kind, text = ev.verdict_compare(table, inst, width, table_budget)
getattr(st, kind)(text)
st.caption("Regret = Orakel minus Verfahren, je Lauf gepaart (Mittel ± Standardfehler). Thompson-Quotient und „erst erkunden“ haben keine Breite; ihre Zeilen ändern sich mit dem Regler nicht.")

st.markdown("---")

# --- Breite -------------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wie viel hängt an der Breite?")
st.caption(f"Instanz {name}, Budget {ev.ganz(table_budget)}: Anteil am Orakel für vier Breiten, jeweils für naiv und beide Quotienten.")
st.plotly_chart(build_width(table, name, table_budget), width="stretch", key="width_chart")
width_rows = []
for w in C.WIDTHS:
    ratio = ev.unknown_cost_ratio(table, name, w, table_budget)
    row = {"Breite": ev.width_text(w)}
    for m in C.WIDTH_METHODS:
        c = T.get(table, name, m, w, table_budget)
        row[C.METHOD_SHORT[m]] = f"{ev.prozent(c['share'])} (Regret {ev.zahl(c['regret'], 1)} ± {ev.zahl(c['se'], 1)})"
    row["Preis des unbekannten Verbrauchs"] = f"{ev.zahl(ratio, 1)}×" if ratio is not None else "nicht bestimmbar (Regret zu klein)"
    width_rows.append(row)
st.dataframe(width_rows, hide_index=True, width="stretch")
kind, text = ev.verdict_sweep(table, inst, table_budget)
getattr(st, kind)(text)
st.caption("„Preis des unbekannten Verbrauchs“ = Regret mit geschätztem durch Regret mit bekanntem Verbrauch. Bei Breite 0,125 liegt er in allen bestimmbaren Zellen unter 1: dort ist der "
           "Regret mit bekanntem Verbrauch höher als mit geschätztem (in F1 und F2 auch stark streuend). Ist der Regret mit bekanntem Verbrauch sehr klein, wird das Verhältnis groß; dann sagt der Regret selbst mehr.")

st.markdown("---")

# --- Erst erkunden ----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Erst erkunden, dann festlegen")
st.caption(f"Je Station {C.EXPLORE_N0} Ziehungen reihum, danach bleibt es bei der Station mit dem größten geschätzten Ertrag je Verbrauch. Keine Breite; der Verbrauch wird geschätzt.")
e1, e2 = st.columns(2)
with e1:
    st.markdown("**Falsche Festlegungen**")
    st.dataframe([{"Instanz": n, "Anteil der Läufe mit falscher Station": ev.prozent(T.get(table, n, "erst", C.DEFAULT_WIDTH, max(C.TABLE_BUDGETS))["wrong"])} for n in C.INSTANCES],
                 hide_index=True, width="stretch")
with e2:
    st.markdown(f"**Kleines Budget (B = {ev.ganz(min(C.TABLE_BUDGETS))}), Instanz {name}**")
    small = min(C.TABLE_BUDGETS)
    explore = T.get(table, name, "erst", C.DEFAULT_WIDTH, small)["share"]
    st.dataframe(
        [{"Breite des Quotienten": ev.width_text(w), "Quotient (unbekannt)": ev.prozent(T.get(table, name, "quot", w, small)["share"]), "Erst erkunden": ev.prozent(explore)} for w in C.WIDTHS],
        hide_index=True, width="stretch",
    )
kind, text = ev.verdict_explore(table, inst)
getattr(st, kind)(text)

st.markdown("---")

# --- Kappung ----------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Die Kappung in S1")
st.caption(
    f"Der Quotient kappt die obere Schranke des Ertrags bei 1 (ein θ kann nicht größer sein). In S1 (Quotienten 1,29 gegen 1,33) hält das den Index von Station A "
    f"bei höchstens 1/0,7; sie wird erst wieder gezogen, wenn der Index von Station B darunter fällt. {C.TABLE_RUNS} Läufe, Verbrauch bekannt, Breiten 1 und 0,5."
)
st.dataframe(
    [{"Breite": ev.width_text(w), "Budget": ev.ganz(r["budget"]), "Ziehungen A (mit Kappung)": ev.zahl(r["arm_cap"], 1), "Regret (mit)": f"{ev.zahl(r['regret_cap'], 1)} ± {ev.zahl(r['se_cap'], 1)}",
      "Ziehungen A (ohne)": ev.zahl(r["arm_free"], 1), "Regret (ohne)": f"{ev.zahl(r['regret_free'], 1)} ± {ev.zahl(r['se_free'], 1)}"} for w in C.CAP_WIDTHS for r in ev.cap_rows(table, "S1", w)],
    hide_index=True, width="stretch",
)
kind, text = ev.verdict_cap(table)
getattr(st, kind)(text)

st.markdown("---")

# --- Von Hand ------------------------------------------------------------------------------------------------------------------------------------------

with st.expander("🧮 Beispiel von Hand: zwei Stationen, Vorrat 3"):
    st.markdown(
        r"""
Station A: θ = 9/10, Verbrauch 3/4. Station B: θ = 1/2, Verbrauch 1/4. Vorrat $B = 3$, der Verbrauch ist hier **fest** (dyadische Brüche, also exakt).

| Verfahren | Ziehungen | Pseudo-Ertrag |
|---|---|---|
| Gierig mit bekanntem θ (immer A) | 4 | 18/5 |
| Orakel (immer B, θ/c = 2) | 12 | 6 |

Gierig mit bekanntem θ erreicht also 3/5 des Orakels, Regret 12/5.

**Naives UCB1** (Breite 1) mit festen Ergebnissen (A liefert immer 1, B immer 0): zuerst A, dann B (je einmal), dann A, A. Die fünfte Ziehung würde den Vorrat überschreiten.
Folge A B A A, Pseudo-Ertrag $3 \cdot \tfrac{9}{10} + \tfrac12 = \tfrac{16}{5}$, also 8/15 des Orakels, Regret 14/5. Die Tests rechnen beides mit Brüchen nach.
        """
    )

# --- Grenzen ----------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
two_fixed, _arm = V.lp_fixed_arm((0.9, 0.5), (0.9, 0.1), 300, 1000)
two_mix, two_p = V.lp_mixture((0.9, 0.5), (0.9, 0.1), 300, 1000)
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Eine begrenzte Größe, die Zeit ist nicht bindend** | Sind zwei Größen knapp (Vorrat und Zeit), kann die beste feste Station nicht reichen. Beispiel (exakt gerechnet, **nicht** gelernt): θ = (0,9; 0,5), c = (0,9; 0,1), Zeit 1000, Vorrat 300: beste feste Station {ev.ganz(two_fixed)}, beste Mischung (Anteil {ev.zahl(two_p)} auf Station A) {ev.ganz(two_mix)}. | LP über Mischungen, LagrangeBwK (Slivkins, Kap. 10; hier nicht gerechnet) |
| **Vergleich mit dem besten festen Arm** | Bei mehreren Ressourcen kann die beste wechselnde Strategie weit besser sein als jeder feste Arm. | Badanidiyuru, Kleinberg und Slivkins, „Bandits with Knapsacks“ |
| **Verbrauch Beta, Ertrag 0 oder 1** | Andere Verteilungen sind nicht gerechnet; kein Verfahren nutzt die Konzentration der Beta-Verteilung. | – |
| **Eigene Instanzen und Regeln** | Breite, Kappung, die 20 Erkundungsziehungen und die Instanzen sind eigene Konstruktion; die Zahlen gelten für sie. | – |
| **Pseudo-Ertrag** | Gewertet wird die Summe der θ, nicht der zufällig gezogene Ertrag. | – |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/bandit-budget-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $K$ Stationen; eine Ziehung bringt einen Ertrag von null oder eins und verbraucht eine zufällige Menge aus einem Vorrat $B$. Gesucht ist eine Regel, die bis zum Aufbrauchen möglichst viel Ertrag sammelt, ohne die Erfolgswahrscheinlichkeiten und den Verbrauch vorher zu kennen.

| Symbol | Bedeutung |
|---|---|
| $\theta_a$, $c_a$ | Erfolgswahrscheinlichkeit und mittlerer Verbrauch der Station $a$ |
| $B$ | Vorrat, der insgesamt verbraucht werden darf |
| $w$ | Breite: wie stark ein Verfahren wenig erprobte Stationen bevorzugt |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/bandit-budget-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** $K$ Stationen; eine Ziehung an Station $a$ bringt den Ertrag $r \in \{0,1\}$ mit $E[r] = \theta_a$ und verbraucht $x \in [0,1]$ mit $E[x] = c_a$.
Gesucht ist eine Regel, die bei Vorrat $B$ den erwarteten Ertrag bis zum Aufbrauchen möglichst groß macht.

| Symbol | Bedeutung |
|---|---|
| $\theta_a, c_a$ | Erfolgswahrscheinlichkeit und mittlerer Verbrauch der Station $a$ |
| $n_a, s_a, v_a$ | Ziehungen, Erfolge und gesamter Verbrauch der Station $a$ bisher |
| $t$ | Zahl der früheren Ziehungen insgesamt |
| $w$ | Breite (Faktor vor dem Vertrauensradius) |

**LP und Lagrange-Preis.** Mit einer Ressource und ohne Zeitgrenze ist der LP-Wert $B \cdot \max_a \theta_a / c_a$; er ist eine Obergrenze **im Erwartungswert** für jede Regel
(Slivkins, *Introduction to Multi-Armed Bandits*, Claim 10.5). Ein Preis je Verbrauchseinheit $\lambda = \max_a \theta_a/c_a$ macht alle Netto-Erträge
$\theta_a - \lambda c_a \le 0$, mit Gleichheit genau bei der besten Station.

**Die Verfahren.** Mit dem Radius $\rho_a = w\sqrt{2 \ln t / n_a}$:
$$\text{naiv: } \frac{s_a}{n_a} + \rho_a, \qquad \text{Quotient: } \frac{\min(1,\ s_a/n_a + \rho_a)}{\max(v_a/n_a - \rho_a,\ 0{,}05)}, \qquad \text{Verbrauch bekannt: } \frac{\min(1,\ s_a/n_a + \rho_a)}{c_a}.$$
Gezogen wird der größte Index; eine nie gezogene Station hat Index unendlich, Gleichstände gewinnt die erste Station. Die Kappung $\min(1, \cdot)$ gilt nur für die Quotienten.
Der Thompson-Quotient zieht $\tilde\theta_a \sim \text{Beta}(1 + s_a, 1 + n_a - s_a)$ und wählt das größte $\tilde\theta_a / c_a$ (**eigene Umsetzung**; verwandt ist Budgeted Thompson Sampling von Xia u. a., arXiv 1505.00146, das auch den Verbrauch aus Beta-Verteilungen zieht; hier nicht ausgeführt).

**Herkunft.** Der Quotienten-UCB ist eine eigene Umsetzung, hergeleitet aus dem LP für eine Ressource; er liegt in der Richtung von UcbBwK (obere Schranke für den Ertrag, untere für den Verbrauch),
aber ohne dessen Konstanten. LagrangeBwK wird nicht ausgeführt, und die Regret-Schranken des Kapitels werden nicht ausgewertet (Konstante unbekannt, eine Zeitgrenze fehlt in diesem Aufbau).
        """
    )

st.markdown("---")
st.markdown(
    "**Weiter in der Reihe „Bandits“:** davor [Spät kommt die Antwort: Bandits mit Verzögerung](https://sebastianhanisch-bandit-verzoegerung-demo.streamlit.app/), "
    "danach [Duell statt Zahl](https://sebastianhanisch-duell-bandit-demo.streamlit.app/). Die Grundverfahren: [Bandit](https://sebastianhanisch-bandit-demo.streamlit.app/). "
    "Knappe Kapazität mit Vorausbuchung: [Revenue Management](https://sebastianhanisch-revenue-management-demo.streamlit.app/); "
    "teure Auswertungen klug wählen: [Bayes-Optimierung](https://sebastianhanisch-bayes-opt-demo.streamlit.app/)."
)
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
