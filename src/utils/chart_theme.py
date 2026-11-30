"""Shared chart theme for the Streamlit analytics views."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

PLOT_BACKGROUND = "#FFFFFF"
PLOT_SURFACE = "#FFFFFF"
PANEL_SURFACE = "#FFFFFF"
PRIMARY_TEXT = "#17263D"
SECONDARY_TEXT = "#64748B"
BORDER = "#E2E8F0"


def style_plotly_figure(
    figure: go.Figure,
    *,
    height: int | None = None,
    margin: dict[str, int] | None = None,
    **layout: Any,
) -> go.Figure:
    """Apply the shared light chart surfaces, labels, gridlines and hover style."""
    defaults: dict[str, Any] = {
        "template": "plotly_white",
        "paper_bgcolor": PLOT_BACKGROUND,
        "plot_bgcolor": PLOT_SURFACE,
        "font": {"family": "Inter, Segoe UI, sans-serif", "color": PRIMARY_TEXT, "size": 12},
        "margin": margin or {"l": 18, "r": 14, "t": 46, "b": 18},
        "hoverlabel": {
            "bgcolor": PANEL_SURFACE,
            "bordercolor": BORDER,
            "font": {"color": PRIMARY_TEXT, "size": 12},
        },
        "xaxis": {
            "showgrid": True,
            "gridcolor": "#E2E8F0",
            "zerolinecolor": BORDER,
            "tickfont": {"color": SECONDARY_TEXT},
            "title_font": {"color": "#17263D"},
        },
        "yaxis": {
            "showgrid": True,
            "gridcolor": "#E2E8F0",
            "zerolinecolor": BORDER,
            "tickfont": {"color": SECONDARY_TEXT},
            "title_font": {"color": "#17263D"},
        },
    }
    if height is not None:
        defaults["height"] = height
    defaults.update(layout)
    figure.update_layout(**defaults)
    axis_style = {
        "showgrid": True,
        "gridcolor": "#E2E8F0",
        "zerolinecolor": BORDER,
        "tickfont": {"color": SECONDARY_TEXT},
        "title_font": {"color": "#17263D"},
    }
    figure.update_annotations(font={"color": PRIMARY_TEXT})
    figure.update_xaxes(**axis_style)
    figure.update_yaxes(**axis_style)
    return figure


def style_matplotlib_figure(figure: Any) -> None:
    """Style existing Matplotlib artists without changing values or global rcParams."""
    figure.set_facecolor(PLOT_SURFACE)
    for axis in figure.axes:
        axis.set_facecolor(PLOT_SURFACE)
        axis.tick_params(colors=SECONDARY_TEXT, labelsize=9)
        axis.xaxis.label.set_color(PRIMARY_TEXT)
        axis.yaxis.label.set_color(PRIMARY_TEXT)
        axis.title.set_color(PRIMARY_TEXT)
        for spine in axis.spines.values():
            spine.set_color(BORDER)
        axis.grid(True, color=BORDER, alpha=0.8, linewidth=0.7)
        for text in axis.texts:
            text.set_color(PRIMARY_TEXT)
        legend = axis.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor(PLOT_SURFACE)
            legend.get_frame().set_edgecolor(BORDER)
            for label in legend.get_texts():
                label.set_color(PRIMARY_TEXT)
    for text in figure.texts:
        text.set_color(PRIMARY_TEXT)
