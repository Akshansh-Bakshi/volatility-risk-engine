"""Figures for out-of-sample VaR forecasts and breach summaries."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.utils.chart_theme import style_matplotlib_figure, style_plotly_figure


def plot_var_forecasts_interactive(
    forecasts: pd.DataFrame,
    *,
    title: str = "Realised losses and one-day-ahead VaR",
) -> go.Figure:
    """Create interactive 95%/99% VaR panels with hoverable breach dates."""
    methods = {
        "GARCH Normal": ("garch", "#2563EB"),
        "EGARCH Normal": ("egarch", "#0D9488"),
        "250-return HS": ("historical", "#475569"),
    }
    required = ["realised_loss_pct"] + [
        f"{prefix}_var{level}_pct"
        for prefix, _ in methods.values()
        for level in (95, 99)
    ] + [
        f"{prefix}_breach{level}"
        for prefix, _ in methods.values()
        for level in (95, 99)
    ]
    missing = [column for column in required if column not in forecasts]
    if missing or forecasts.empty:
        message = f"Missing VaR plot columns: {', '.join(missing)}." if missing else "Forecast frame is empty."
        raise ValueError(message)

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=("95% confidence", "99% confidence"),
    )
    has_breaches = any(
        forecasts[f"{prefix}_breach{level}"].astype(bool).any()
        for prefix, _ in methods.values()
        for level in (95, 99)
    )
    for row, level in enumerate((95, 99), start=1):
        figure.add_trace(
            go.Scatter(
                x=forecasts.index,
                y=forecasts["realised_loss_pct"],
                mode="lines",
                name="Realised loss",
                legendgroup="realised",
                showlegend=row == 1,
                line={"color": "#64748B", "width": 1.25},
                hovertemplate="%{x|%d %b %Y}<br>Realised loss: %{y:.3f}%<extra></extra>",
            ),
            row=row,
            col=1,
        )
        for method, (prefix, color) in methods.items():
            figure.add_trace(
                go.Scatter(
                    x=forecasts.index,
                    y=forecasts[f"{prefix}_var{level}_pct"],
                    mode="lines",
                    name=method,
                    legendgroup=prefix,
                    showlegend=row == 1,
                    line={"color": color, "width": 1.65, "dash": {95: {"garch": "solid", "egarch": "dash", "historical": "dot"}, 99: {"garch": "dash", "egarch": "dashdot", "historical": "longdashdot"}}[level][prefix]},
                    hovertemplate=f"%{{x|%d %b %Y}}<br>{method} VaR{level}: %{{y:.3f}}%<extra></extra>",
                ),
                row=row,
                col=1,
            )
            breaches = forecasts[f"{prefix}_breach{level}"].astype(bool)
            if breaches.any():
                figure.add_trace(
                    go.Scatter(
                        x=forecasts.index[breaches],
                        y=forecasts.loc[breaches, "realised_loss_pct"],
                        mode="markers",
                        name="VaR breach",
                        legendgroup="breach",
                        showlegend=False,
                        marker={"color": "#DC2626", "symbol": "x", "size": 9, "line": {"width": 1.5}},
                        hovertemplate="%{x|%d %b %Y}<br>VaR breach · realised loss: %{y:.3f}%<extra></extra>",
                    ),
                    row=row,
                    col=1,
                )
        figure.add_hline(y=0, line_color="#64748B", line_width=0.7, row=row, col=1)
        figure.update_yaxes(title_text="Loss / VaR (% return points)", row=row, col=1)
    if has_breaches:
        figure.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name="VaR breach",
                marker={"color": "#DC2626", "symbol": "x", "size": 9},
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
    figure.update_xaxes(title_text="Date", row=2, col=1)
    return style_plotly_figure(
        figure,
        title=title,
        height=560,
        margin={"l": 18, "r": 18, "t": 82, "b": 26},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.1, "x": 0},
    )


def plot_var_forecasts(
    forecasts: pd.DataFrame,
    *,
    title: str = "Realised losses and one-day-ahead VaR",
    figsize: tuple[float, float] = (14, 8),
) -> "matplotlib.figure.Figure":  # type: ignore[name-defined]
    """Plot realised losses, all method thresholds and breaches at 95%/99%."""
    import matplotlib.figure as _mfig

    methods = {
        "GARCH Normal": "garch",
        "EGARCH Normal": "egarch",
        "250-return HS": "historical",
    }
    required = ["realised_loss_pct"] + [
        f"{prefix}_var{level}_pct"
        for prefix in methods.values()
        for level in (95, 99)
    ] + [
        f"{prefix}_breach{level}"
        for prefix in methods.values()
        for level in (95, 99)
    ]
    missing = [column for column in required if column not in forecasts]
    if missing or forecasts.empty:
        message = f"Missing VaR plot columns: {', '.join(missing)}." if missing else "Forecast frame is empty."
        raise ValueError(message)

    colors = {"garch": "#2563EB", "egarch": "#0D9488", "historical": "#475569"}
    fig = _mfig.Figure(figsize=figsize, tight_layout=True)
    fig.set_facecolor("#FFFFFF")
    for axis_number, level in enumerate((95, 99), start=1):
        ax = fig.add_subplot(2, 1, axis_number)
        ax.plot(
            forecasts.index,
            forecasts["realised_loss_pct"],
            color="#64748B",
            linewidth=0.9,
            alpha=0.7,
            label="Realised loss",
        )
        for method, prefix in methods.items():
            threshold = forecasts[f"{prefix}_var{level}_pct"]
            ax.plot(
                forecasts.index,
                threshold,
                color=colors[prefix],
                linestyle={"garch": "-", "egarch": "--", "historical": ":"}[prefix],
                linewidth=1.2,
                label=f"{method} VaR{level}",
            )
            breach_mask = forecasts[f"{prefix}_breach{level}"].astype(bool)
            if breach_mask.any():
                ax.scatter(
                    forecasts.index[breach_mask],
                    forecasts.loc[breach_mask, "realised_loss_pct"],
                    color="#DC2626",
                    marker="x",
                    s=34,
                    zorder=4,
                    label=f"{method} breach",
                )
        ax.axhline(0.0, color="#64748B", linewidth=0.7)
        ax.set_ylabel("Loss / VaR (% return points)")
        ax.set_title(f"{level}% confidence")
        ax.grid(True, color="#E2E8F0", alpha=0.8, linewidth=0.7)
        ax.legend(fontsize=8, ncol=2)
        if axis_number == 2:
            ax.set_xlabel("Date")
    fig.suptitle(title, color="#17263D", fontsize=13, fontweight="semibold")
    style_matplotlib_figure(fig)
    return fig


def plot_var_breach_counts(
    summary: pd.DataFrame,
    *,
    title: str = "VaR breach counts by method",
    figsize: tuple[float, float] = (10, 5),
) -> "matplotlib.figure.Figure":  # type: ignore[name-defined]
    """Plot observed breach counts and expected counts for each method/level."""
    import matplotlib.figure as _mfig

    required = {"method", "confidence", "breach_count", "sample_size", "expected_breach_rate"}
    if not required.issubset(summary.columns):
        missing = sorted(required - set(summary.columns))
        raise ValueError(f"Summary is missing required column(s): {', '.join(missing)}.")
    methods = list(dict.fromkeys(summary["method"].tolist()))
    levels = sorted(summary["confidence"].unique())
    fig = _mfig.Figure(figsize=figsize, tight_layout=True)
    ax = fig.add_subplot(1, 1, 1)
    fig.set_facecolor("#FFFFFF")
    width = 0.8 / max(len(levels), 1)
    base = pd.Series(range(len(methods)), index=methods, dtype=float)
    for level_index, confidence in enumerate(levels):
        rows = summary.loc[summary["confidence"] == confidence].set_index("method")
        positions = base.to_numpy() - 0.4 + width / 2 + level_index * width
        observed = [float(rows.loc[method, "breach_count"]) for method in methods]
        expected = [
            float(rows.loc[method, "sample_size"] * rows.loc[method, "expected_breach_rate"])
            for method in methods
        ]
        ax.bar(positions, observed, width=width, color="#DC2626", hatch="" if level_index == 0 else "//", alpha=0.85, label=f"Observed {confidence:.0%}")
        ax.scatter(positions, expected, marker="_", color="#17263D", s=120, zorder=4,
                   label=f"Expected {confidence:.0%}")
    ax.set_xticks(base.to_numpy(), methods, rotation=12, ha="right")
    ax.set_ylabel("Breach count")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", color="#E2E8F0", alpha=0.8, linewidth=0.7)
    style_matplotlib_figure(fig)
    return fig
