"""Small shared helpers for the new dashboard tabs."""
from html import escape
from pathlib import Path

import pandas as pd

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
CLEAN = ROOT / "data" / "processed"
METRICS = ROOT / "artifacts" / "metrics"
MODELS = ROOT / "artifacts" / "models"

NAVY = "#10264a"
BLUE = ["#0b63b6", "#5bb3e8", "#10264a", "#2a8c82", "#7d8fe0"]
GOLD = "#d4af37"
SILVER = "#a8a9ad"
BRONZE = "#cd7f32"
ACCENT = "#2a8c82"


def read(path, **kwargs):
    kwargs.setdefault("low_memory", False)
    return pd.read_csv(path, **kwargs)


def style(fig, height=None, showlegend=True):
    fig.update_layout(
        template="plotly_white",
        colorway=BLUE,
        font_color=NAVY,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=40, r=20, t=55, b=40),
        showlegend=showlegend,
    )
    if height:
        fig.update_layout(height=height)
    return fig


def kpi_html(items):
    """Render a row of KPI cards using the existing .stats CSS."""
    return '<div class="stats">' + "".join(
        f"<div><b>{escape(str(value))}</b>{escape(str(label))}</div>" for label, value in items
    ) + "</div>"
