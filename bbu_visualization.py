"""Plotly-Figuren (alle Achsen fest, fixedrange)."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import bbu_constants as C
import bbu_tables as T
import bbu_vehicle as V

MAX_POINTS = 2000


def _fix(fig, height):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def build_arms(inst: V.Instance) -> go.Figure:
    """Stationen: Verbrauch gegen Ertrag je Ziehung; die Steigung des Strahls vom Ursprung ist der Ertrag je Verbrauch."""
    fig = go.Figure()
    top = max(inst.cost) * 1.15
    best = inst.best_ratio
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top * inst.ratio[best]], mode="lines", name="bester Ertrag je Verbrauch",
                             line=dict(color=C.METHOD_COLORS["quotk"], dash="dash"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[0, top], y=[inst.theta[inst.best_draw]] * 2, mode="lines", name="höchster Ertrag je Ziehung",
                             line=dict(color=C.METHOD_COLORS["naiv"], dash="dot"), hoverinfo="skip"))
    for i in range(inst.K):
        fig.add_trace(go.Scatter(x=[float(inst.cost[i])], y=[float(inst.theta[i])], mode="markers", name=C.ARM_NAMES[i],
                                 marker=dict(size=14, color=C.ARM_COLORS[i]),
                                 hovertemplate=f"{C.ARM_NAMES[i]}<br>Verbrauch %{{x:.2f}}<br>Ertrag %{{y:.2f}}<extra></extra>"))
    fig.update_xaxes(title_text="mittlerer Verbrauch c je Ziehung", range=[0, top])
    fig.update_yaxes(title_text="Ertrag je Ziehung θ", range=[0, 1.05])
    return _fix(fig, 380)


def _thin(length: int) -> np.ndarray:
    """Höchstens MAX_POINTS gleichmäßig verteilte Indizes (mit dem letzten)."""
    if length <= MAX_POINTS:
        return np.arange(length)
    return np.unique(np.linspace(0, length - 1, MAX_POINTS).astype(int))


def build_run_path(record, inst: V.Instance, budget: int) -> go.Figure:
    """Oben: Restbudget nach jeder Ziehung; unten: gewählte Station je Ziehung (ausgedünnt)."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=("Restbudget", "gewählte Station"))
    n = len(record.arms)
    idx = _thin(n)
    fig.add_trace(go.Scatter(x=idx + 1, y=budget - record.spent[idx], mode="lines", showlegend=False, line=dict(color="#7f7f7f")), row=1, col=1)
    fig.add_trace(go.Scattergl(x=idx + 1, y=[C.ARM_NAMES[a] for a in record.arms[idx]], mode="markers", showlegend=False,
                               marker=dict(size=4, color=[C.ARM_COLORS[a] for a in record.arms[idx]])), row=2, col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=list(C.ARM_NAMES[: inst.K]), row=2, col=1)
    fig.update_xaxes(title_text="Ziehung", row=2, col=1)
    return _fix(fig, 420)


def build_run_yield(record, inst: V.Instance, method: str) -> go.Figure:
    """Pseudo-Ertrag gegen den verbrauchten Vorrat, dazu die Gerade des Orakels (LP-Wert)."""
    idx = _thin(len(record.arms))
    fig = go.Figure()
    top = float(record.spent[-1]) if len(record.spent) else 1.0
    fig.add_trace(go.Scatter(x=[0, top], y=[0, V.lp_value(inst, top)], mode="lines", name="Orakel (Erwartungswert)",
                             line=dict(color=C.METHOD_COLORS["orakel"], dash="dash")))
    fig.add_trace(go.Scatter(x=record.spent[idx], y=record.yields[idx], mode="lines", name=C.METHOD_SHORT[method], line=dict(color=C.METHOD_COLORS[method])))
    fig.update_xaxes(title_text="verbrauchter Vorrat")
    fig.update_yaxes(title_text="Pseudo-Ertrag")
    return _fix(fig, 340)


def build_shares(table: dict, name: str, width: float, budget: int) -> go.Figure:
    """Anteil am Orakel über das Budget (logarithmisch), je Verfahren."""
    fig = go.Figure()
    for m in C.METHODS:
        ys = [100.0 * T.get(table, name, m, width, b)["share"] for b in C.TABLE_BUDGETS]
        fig.add_trace(go.Scatter(x=list(C.TABLE_BUDGETS), y=ys, mode="lines+markers", name=C.METHOD_SHORT[m], line=dict(color=C.METHOD_COLORS[m])))
    fig.add_vline(x=budget, line=dict(color="rgba(128,128,128,0.6)", dash="dot"))
    fig.update_xaxes(type="log", title_text="Budget B")
    fig.update_yaxes(title_text="Anteil am Orakel (%)")
    return _fix(fig, 360)


def build_width(table: dict, name: str, budget: int) -> go.Figure:
    """Anteil am Orakel je Breite (naiv und beide Quotienten)."""
    fig = go.Figure()
    labels = [f"{w:g}".replace(".", ",") for w in C.WIDTHS]
    for m in C.WIDTH_METHODS:
        ys = [100.0 * T.get(table, name, m, w, budget)["share"] for w in C.WIDTHS]
        fig.add_trace(go.Bar(x=labels, y=ys, name=C.METHOD_SHORT[m], marker_color=C.METHOD_COLORS[m]))
    fig.update_xaxes(title_text="Breite (Faktor vor dem Vertrauensradius)", type="category")
    fig.update_yaxes(title_text="Anteil am Orakel (%)", range=[0, 105])
    fig.update_layout(barmode="group")
    return _fix(fig, 340)
