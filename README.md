# Bandits mit Budget – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-bandit-budget-demo.streamlit.app/)**

Achtes Stück der Reihe „Bandits: Entscheiden, während man lernt“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Vehikel sind die **Ladestationen** der Demo [Bandit](https://sebastianhanisch-bandit-demo.streamlit.app/): Ein Lagerroboter wählt immer wieder eine Station. Neu ist, dass jede Ladung **Akkuladung oder Lagerbestand verbraucht** und der Vorrat begrenzt ist.
Das vorige Stück ist [Spät kommt die Antwort: Bandits mit Verzögerung](https://sebastianhanisch-bandit-verzoegerung-demo.streamlit.app/), das nächste [Duell statt Zahl](https://sebastianhanisch-duell-bandit-demo.streamlit.app/).

## Warum dieses Problem

Ein UCB1, das den Ertrag je Ladung maximiert, schaut nicht darauf, wie viel die Ladung verbraucht. Wenn die Station mit dem höchsten Ertrag je Ladung auch besonders viel verbraucht, holt eine andere Station aus demselben Vorrat mehr heraus.
**Die Kernfrage:** Was kostet es, den Ertrag je Ziehung statt den Ertrag je verbrauchter Einheit zu maximieren, und wann kostet es nichts?

## Modell

* **Stationen:** Erfolgswahrscheinlichkeit θ und mittlerer Verbrauch c. Ertrag je Ziehung 0 oder 1 (Bernoulli), Verbrauch Beta-verteilt mit Mittel c und Konzentration 10.
* **Spielende:** bei der ersten Ziehung, die den Vorrat B überschreiten würde; sie zählt nicht (so auch Slivkins, Abschnitt 10.1).
* **Wertung:** Pseudo-Ertrag (Summe der θ der gezogenen Stationen). Das **Orakel** zieht immer die Station mit dem größten θ/c; der **Regret** ist Orakel minus Verfahren, je Lauf gepaart.
* **Instanzen (eigene Konstruktion):**

| Instanz | θ | c | θ/c | Spitze je Ziehung / je Verbrauch |
|---|---|---|---|---|
| F1 | 0,9 / 0,5 / 0,3 | 0,9 / 0,2 / 0,25 | 1,0 / 2,5 / 1,2 | verschieden |
| F2 | 0,9 / 0,7 / 0,5 / 0,4 / 0,3 | 0,8 / 0,5 / 0,2 / 0,4 / 0,25 | 1,125 / 1,4 / 2,5 / 1,0 / 1,2 | verschieden |
| N1 | 0,7 / 0,5 / 0,4 | 0,5 / 0,5 / 0,5 | 1,4 / 1,0 / 0,8 | gleich (gleicher Verbrauch) |
| N2 | 0,9 / 0,6 / 0,3 | 0,3 / 0,4 / 0,5 | 3,0 / 1,5 / 0,6 | gleich (anderer Verbrauch) |
| S1 | 0,9 / 0,6 | 0,7 / 0,45 | 1,29 / 1,33 | verschieden, aber fast gleich |

* **Verfahren:** UCB1 je Ziehung (naiv), Quotienten-UCB mit geschätztem oder bekanntem Verbrauch, Thompson-Quotient (Verbrauch bekannt, **eigene Umsetzung**; ein verwandtes Verfahren steht unter „Quellen“) und „erst erkunden“ (je Station 20 Ziehungen, dann feste Wahl des besten geschätzten Quotienten).
* **Gleiche Breite:** Der Vertrauensradius ist w·√(2 ln t / n); der Faktor w (**Breite**: 1, 0,5, 0,25 oder 0,125) wirkt auf naiv und beide Quotienten gleich. Thompson und „erst erkunden“ haben keinen Radius.

## Methodik

* **Vorgerechnete Tabelle** `bbu_tabelle.json` (Skript `tools/bbu_tabellen.py`): 300 gekoppelte Läufe je Zelle, Zufalls-Seed 20261216, Budgets 100, 300, 1000, 3000, 10 000 (Kappungs-Experiment bis 100 000). Die Tests rechnen Teile davon nach (Budgets bis 1000).
* **Kopplung:** Die j-te Ziehung an einer Station hat in jedem Verfahren denselben Ertrag und Verbrauch.
* **Wachstum:** Steigung von log Regret gegen log B über B = 300, 1000, 3000, 10 000: ab 0,9 „linear“, bis 0,7 „unterlinear“, dazwischen „unklar“. „linear“ oder „unterlinear“ gilt nur, wenn auch der letzte Abschnitt (zwischen den beiden größten zählenden Budgets) in dasselbe Band fällt, sonst „unklar“. Eine Zelle zählt nur, wenn ihr Regret über 2 Standardfehlern liegt und mindestens 1 Erfolg beträgt; unter 3 zählenden Zellen bleibt das Urteil „unklar“.
* **Ein Lauf** (Abschnitt 2 der App) rechnet live mit dem gewählten Zufalls-Seed; Zufallsquelle SplitMix64 (`bbu_rng.py`), Beta-Werte über `scipy.special.betaincinv`.
* Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen stehen in `tests/test_claims.py`. „Anteil“ ist der mittlere Pseudo-Ertrag geteilt durch den des Orakels (300 Läufe).

| Frage | Befund |
|---|---|
| Was kostet das naive Verfahren, wenn die Spitzen verschieden sind? | F1: Anteil **40,0 bis 43,8 %** (alle vier Breiten, alle fünf Budgets), Regret linear (Steigung 1,00 bis 1,02). F2: 45,0 bis 48,7 %, linear (1,00 bis 1,01). Wer immer die Station mit dem höchsten θ zieht, käme auf θ/c dieser Station geteilt durch das beste θ/c: 40 % (F1), 45 % (F2). |
| Und wenn sich die Quotienten kaum unterscheiden (S1)? | Naiv 96,4 bis 97,0 %, trotzdem linear (1,01 bis 1,03). Der Quotient (Verbrauch unbekannt) liegt bei 98,2 bis 99,5 %; sein Regret ist bei Breite 1 bis B = 10 000 ebenfalls linear (Steigung 1,03, Regret 141). Bei Breite 0,5, 0,25 und 0,125 ist das Urteil „unklar“ (Gesamtsteigung 0,92 / 0,73 / 0,73, letzter Abschnitt 0,79 / 0,63 / 0,65): die Kurve flacht ab. |
| Wie gut ist das Verhältnis-Verfahren? | Gleiche Breite: in F1, F2 und S1 liegt der Quotient mit unbekanntem Verbrauch in **allen** 60 Zellen (4 Breiten, 5 Budgets, 3 Instanzen) vor naiv: F1 um 37,2 bis 59,8 Prozentpunkte, F2 um 9,7 bis 54,5, S1 um 1,4 bis 3,1. In F1 wächst sein Regret unterlinear (0,09 bis 0,41) und er erreicht bei B = 10 000 mindestens 97,3 %. |
| Gilt „Verhältnis ist immer besser“? | **Nein.** Bei gleicher Spitze (N1, N2) liegt naiv bei Breite 1, 0,5 und 0,25 in jeder Zelle vorn oder gleichauf, um 0,1 bis 15,5 Prozentpunkte. Nur bei Breite 0,125 liegt der Quotient vorn (3,1 bis 6,0 Punkte), und dort bleibt auch das naive in einem Teil der Läufe auf einer anderen als der besten Station hängen (B = 1000: N1 23,7 %, N2 8,0 %; Regret bei B = 10 000: N1 638 ± 87, N2 1207 ± 235). Die 3,1 bis 6,0 Punkte gelten für den Tabellen-Seed; mit den Seeds 1, 3, 4 und 5 sind es bei B = 100 nur 1,3 bis 3,9. |
| Ist gleiche Breite ein fairer Vergleich? | Gleiche Breite heißt nicht gleich viel Erkundung. Nimmt jedes Verfahren seine beste der vier Breiten, bleibt der Quotient in F1, F2 und S1 in allen 15 Zellen vorn (in S1 um 2,1 bis 2,8 Punkte); in N1 liegt naiv um 0,1 bis 0,8 Punkte vorn, in N2 der Quotient um 0,01 bis 0,34. |
| Wie viel hängt an der Breite? | Die absoluten Zahlen stark: F1, B = 1000, Quotient unbekannt, Breite 1 / 0,5 / 0,25 / 0,125: Regret 312 / 119 / 37 / 15, Anteil 87,5 / 95,3 / 98,5 / 99,4 %. |
| Was kostet es, den Verbrauch schätzen zu müssen? | Regret unbekannt durch bekannt, B = 1000, Breiten 1 bis 0,25: F1 6,6 bis 10,2, F2 7,8 bis 17,7, N1 2,0 bis 4,3 (in diesen drei bei allen Budgets mindestens 1,5). **Bei Breite 0,125 kehrt es sich um** (unter 1 in allen bestimmbaren Zellen): dann ist der Regret mit bekanntem Verbrauch höher und in F1 und F2 stark streuend (B = 10 000: 465 ± 121 und 679 ± 148, bei Breite 0,25 nur 7 und 10). In S1 ist der unbekannte Verbrauch nicht durchweg teurer (B = 1000: 1,75 bei Breite 0,5, 0,66 bei 0,25). In N2 ist das Verhältnis bei den Breiten 0,25 bis 1 groß (7- bis 375-fach), weil der Regret mit bekanntem Verbrauch nur 1,7 bis 2,8 beträgt. |
| Thompson-Quotient (Verbrauch bekannt, eigene Umsetzung) | F1: Anteil 97,2 % (B = 100) bis 100,0 % (B = 10 000), Regret 7,1 bis 11,8 (Steigung 0,11); der Quotient mit bekanntem Verbrauch (Breite 0,5) hat 7,2 bis 16,4. |
| Erst erkunden, dann festlegen | Nach 20 Ziehungen je Station liegt das Verfahren in F1 5,0 %, F2 7,3 %, N1 15,0 %, N2 0,0 %, S1 45,7 % der Läufe auf einer anderen als der besten Station fest. In F1 ist der Regret bei B = 10 000 682 ± 163, beim Quotienten (Breite 0,5) 198. |
| Ist „erst erkunden“ bei kleinem Budget schlecht? | Nicht durchweg. B = 100: bei Breite 1 und 0,5 liegt es in F1, F2, N1 und N2 vor dem Quotienten (F1 bei 0,5: 84,7 gegen 82,4 %), in S1 dahinter. Bei Breite 0,25 liegt der Quotient in F1, F2 und N2 klar vorn (5,4 bis 7,8 Punkte); in N1 und S1 liegen beide weniger als 1 Punkt auseinander. Bei 0,125 liegt er in F1, F2, N1 und N2 vorn, in S1 praktisch gleichauf (98,3 gegen 98,4 %). |
| Die Kappung in S1 | Der Quotient kappt die obere Schranke des Ertrags bei 1. Mit bekanntem Verbrauch zieht er Station A (θ = 0,9) bis B = 1000 nur einmal (Regret unter 1), bei B = 3000 54-mal, bei 10 000 2815-mal, bei 100 000 9769-mal. Ohne Kappung ist der Regret bei B = 100 bis 3000 2 bis 38, ab B = 10 000 sind beide gleich (94, 187, 325 bei 10 000, 30 000, 100 000). Die hohe Steigung zwischen 1000 und 10 000 mit Kappung ist also kein lineares Wachstum; das Verdikt für S1 (Breite 1) bleibt „unklar“. Bei der Voreinstellung, Breite 0,5, zeigt sich derselbe Anlauf: Regret 8,9 / 26,5 / 54 / 83 bei B = 1000, 3000, 10 000, 30 000, Abschnittssteigungen von 300 bis 30 000: 1,65 / 0,99 / 0,59 / 0,40; das Verdikt ist dort „unklar“. |
| Orakel gegen LP-Wert B·max θ/c | In allen Zellen höchstens 0,31 % Abstand. |

## Ehrliche Grenzen

* **Eine begrenzte Größe, Zeit nicht bindend.** Sind zwei Größen knapp, kann die beste feste Station nicht reichen: Bei θ = (0,9; 0,5), c = (0,9; 0,1), Zeit 1000 und Vorrat 300 bringt die beste feste Station 500, die beste Mischung (Anteil 0,25 auf der ersten) 600. Das ist als LP gerechnet, **nicht gelernt**.
* **Vergleich mit dem besten festen Arm.** Badanidiyuru, Kleinberg und Slivkins vergleichen mit der besten dynamischen Politik, die bei mehreren Ressourcen weit besser sein kann.
* **LagrangeBwK und UcbBwK werden nicht ausgeführt,** und die Regret-Schranken aus Kapitel 10 werden nicht in Zahlen ausgewertet (Konstanten unbekannt, eine Zeitgrenze fehlt).
* **Breite, Kappung, die 20 Erkundungsziehungen und die Instanzen sind eigene Konstruktion.** Die Zahlen gelten für sie, nicht für Bandits mit Budget allgemein.
* **Die Ursachen sind nicht gemessen,** bis auf die Kappung (Ziehungen je Station).
* **Verbrauch Beta, Ertrag 0 oder 1, Pseudo-Ertrag:** andere Verteilungen und der zufällige Ertrag sind nicht gerechnet.

## Quellen

* A. Slivkins, *Introduction to Multi-Armed Bandits* (arXiv 1904.07272v8), Kapitel 10: Spielregel mit Ende bei Überschreitung (10.1), Claim 10.5 (der LP-Wert ist eine Obergrenze im Erwartungswert), bei einer Ressource ohne Zeitgrenze ist die beste feste Verteilung nicht besser als der beste feste Arm (Abschnitt 10.5), UcbBwK und LagrangeBwK (hier nicht ausgeführt). Die Aussage zu „erst erkunden“ bei kleinem Budget (Übung 10.1a) betrifft einen anderen Aufbau (fester Zeithorizont, zweite Ressource, eigene Instanz) und wird hier **nicht** getestet.
* A. Badanidiyuru, R. Kleinberg, A. Slivkins, *Bandits with Knapsacks* (arXiv 1305.2545v8), Abschnitte 1.1 und 1.2: Modell und Hauptergebnisse; verglichen wird dort mit der optimalen dynamischen Politik.
* Quotienten-UCB und Thompson-Quotient sind eigene Umsetzungen, der erste hergeleitet aus dem LP für eine Ressource (in der Richtung von UcbBwK, ohne dessen Konstanten). Mit dem Thompson-Quotienten verwandt ist Budgeted Thompson Sampling (Y. Xia u. a., *Thompson Sampling for Budgeted Multi-armed Bandits*, arXiv 1505.00146v1, Algorithmus 1): je Station Ertrag **und** Verbrauch aus Beta-Verteilungen ziehen und das größte Verhältnis wählen. Hier ist der Verbrauch dagegen bekannt; BTS wird nicht ausgeführt und nicht verglichen.

## Verifikation

Die Suite hat 153 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14 und in der Linux-CI mit Python 3.12.

* **Handrechnung** (`tests/test_algorithm.py`): zwei Stationen, Vorrat 3, fester Verbrauch 3/4 und 1/4: gierig mit bekanntem θ 4 Ziehungen und 18/5, Orakel 12 Ziehungen und 6; naives UCB1 mit festen Ergebnissen Folge A B A A und 16/5. Außerdem die Zufallsquelle gegen eine Skalar-Fassung und die vektorisierten Verfahren gegen eine langsame Skalar-Fassung.
* **Orakel** (`tests/test_oracle_budget.py`): LP-Wert gegen `scipy.optimize.linprog`, Lagrange-Preis gegen Quotient, Mischung bei zwei Größen gegen den Löser, alle Folgen der Mini-Instanz aufgezählt.
* **Eigenschaften** (`tests/test_eigenschaften_budget.py`): Orakel im Rahmen des LP-Werts, Kopplung, mehr Budget nie weniger Ertrag.
* **Literatur** (`tests/test_literatur_budget.py`): Claim 10.5 im Mittel.
* **Tabelle, Verdikte, Zahlen der README** (`tests/test_tabelle.py`, `tests/test_verdicts.py`, `tests/test_claims.py`), **Presets** (`tests/test_presets.py`).
* **Oberfläche:** AppTest (jeder Button, jeder Regler an Minimum und Maximum, jedes Verfahren, alle zugleich), Layout und Footer.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen |
| `app.py` | Streamlit-App |
| `bbu_algorithms.py` | Verfahren, Spielende, Orakel |
| `bbu_constants.py` | Instanzen, Regler, feste Annahmen, Farben, Presets |
| `bbu_evaluation.py` | Rangfolgen, Wachstumsurteil, Verdikte |
| `bbu_layout.py` | Fester Kopf (Stylesheet) |
| `bbu_presets.py` | Permalink, Presets, Zufalls-Seed |
| `bbu_rng.py` | Zufallsquelle SplitMix64 |
| `bbu_tabelle.json` | vorgerechnete Ergebnisse |
| `bbu_tables.py` | Zellen rechnen und lesen |
| `bbu_vehicle.py` | Ladestationen mit Verbrauch, LP-Werte |
| `bbu_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit, plus pytest |
| `tools/bbu_tabellen.py` | Tabelle neu rechnen |
| `tests/` | siehe Verifikation |

## Bewusst nicht umgesetzt

* **LagrangeBwK, UcbBwK und Lernverfahren für zwei knappe Größen:** nur beschrieben bzw. als LP gerechnet.
* **Lange Horizonte jenseits B = 10 000:** nur das Kappungs-Experiment in S1.
* **PDF-Export:** nicht vorhanden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
