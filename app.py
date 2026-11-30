"""Streamlit entry point for the Volatility Analytics & Market Risk Engine."""

from __future__ import annotations

import html
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import get_settings
from src.backtesting.var_tests import christoffersen_conditional_coverage, christoffersen_independence, kupiec_pof
from src.data.factory import create_market_data_loader
from src.data.loader import MarketDataLoader
from src.data.market_data import MarketData, MarketDataRequest
from src.evaluation.unified import classify_volatility_regime, fz0_var_es_score, summarize_by_regime
from src.exceptions import ConfigurationError, DataError, PreprocessingError, StatisticsError
from src.logging_config import PACKAGE_LOGGER_NAME, configure_logging
from src.preprocessing.returns import build_return_series
from src.preprocessing.return_series import ReturnSeries
from src.risk.figures import plot_var_forecasts_interactive
from src.utils.chart_theme import style_matplotlib_figure, style_plotly_figure
from src.statistics.dashboard import DashboardMetrics, calculate_dashboard_metrics
from src.statistics.diagnostics import ReturnDiagnostics, plot_acf, plot_pacf, run_all_diagnostics
from src.statistics.descriptive import ReturnStats, compute_return_stats
from src.statistics.profile import DatasetProfile, build_dataset_profile

APP_TITLE = "Volatility Analytics"
DEFAULT_SYNOPSIS_TICKER = "^NSEI"
MIN_SYNOPSIS_OBSERVATIONS = 500
VAR_RESULTS_DIR = Path(__file__).resolve().parent / "results" / "var_backtesting" / "nifty50"
VAR_RESULTS_STALE_AFTER = timedelta(days=30)
RISK_MONITORING_RESULTS_DIR = Path(__file__).resolve().parent / "results" / "risk_monitoring" / "nifty50"
STRESS_TESTING_RESULTS_DIR = Path(__file__).resolve().parent / "results" / "stress_testing" / "nifty50"
ADVANCED_FORECAST_RESULTS_DIR = Path(__file__).resolve().parent / "results" / "advanced_forecasting" / "nifty50"
ASSET_PRESETS: dict[str, dict[str, str]] = {
    "India": {
        "NIFTY 50 (^NSEI)": "^NSEI",
        "SENSEX (^BSESN)": "^BSESN",
        "RELIANCE (RELIANCE.NS)": "RELIANCE.NS",
        "TCS (TCS.NS)": "TCS.NS",
        "HDFC Bank (HDFCBANK.NS)": "HDFCBANK.NS",
    },
    "United States": {
        "S&P 500 (^GSPC)": "^GSPC",
        "Apple (AAPL)": "AAPL",
        "Microsoft (MSFT)": "MSFT",
        "NVIDIA (NVDA)": "NVDA",
        "Tesla (TSLA)": "TSLA",
    },
}

logger = logging.getLogger(f"{PACKAGE_LOGGER_NAME}.app")


@dataclass(frozen=True)
class SynopsisData:
    """Existing Stage 4 EDA objects assembled for the dashboard."""

    market_data: MarketData
    returns: ReturnSeries
    profile: DatasetProfile
    stats: ReturnStats


@dataclass(frozen=True)
class VaRDashboardArtifacts:
    """Validated saved Stage 10 results for presentation in the dashboard."""

    forecasts: pd.DataFrame | None
    summary: pd.DataFrame | None
    metadata: dict[str, Any] | None
    artifacts_saved_at: datetime | None
    status: str
    message: str

    @property
    def available(self) -> bool:
        return self.forecasts is not None and self.summary is not None and self.metadata is not None


@dataclass(frozen=True)
class ForecastDashboardArtifacts:
    """Validated saved Stage 12A forecast artifacts for dashboard display."""

    forecasts: pd.DataFrame | None
    metrics: pd.DataFrame | None
    metadata: dict[str, Any] | None
    status: str
    message: str

    @property
    def available(self) -> bool:
        return self.forecasts is not None and self.metrics is not None and self.metadata is not None


@dataclass(frozen=True)
class Stage13DashboardArtifacts:
    """Validated Stage 13 rolling-risk and stress artifacts for display."""

    monitoring: pd.DataFrame | None
    summary: dict[str, Any] | None
    risk_metadata: dict[str, Any] | None
    scenarios: pd.DataFrame | None
    stress_metadata: dict[str, Any] | None
    status: str
    message: str
    risk_status: str = "missing"
    risk_message: str = "Stage 13A monitoring results are unavailable."
    stress_status: str = "missing"
    stress_message: str = "Stage 13B stress results are unavailable."

    @property
    def risk_available(self) -> bool:
        return self.monitoring is not None and self.summary is not None and self.risk_metadata is not None and self.risk_status in {"ready", "stale"}

    @property
    def stress_available(self) -> bool:
        return self.scenarios is not None and self.stress_metadata is not None and self.stress_status in {"ready", "stale"}

    @property
    def available(self) -> bool:
        return self.risk_available and self.stress_available


def _metadata_is_stale(metadata: dict[str, Any], *, now: datetime, saved_at: datetime) -> bool:
    """Treat either old source data or an old artifact generation as stale."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    generated_value = metadata.get("created_at_utc")
    generated = datetime.fromisoformat(generated_value) if generated_value else saved_at
    retrieved = datetime.fromisoformat(
        metadata.get("data", {}).get("retrieved_at_utc")
        or metadata.get("data", {}).get("data_fetched_at_utc")
        or metadata.get("data_fetched_at_utc")
    )
    if generated.tzinfo is None or retrieved.tzinfo is None:
        raise ValueError("artifact timestamps must include a timezone")
    limit = VAR_RESULTS_STALE_AFTER
    return any(now.astimezone(timezone.utc) - stamp.astimezone(timezone.utc) > limit for stamp in (generated, retrieved, saved_at))


def load_stage13_dashboard_artifacts(
    risk_directory: Path | None = None,
    stress_directory: Path | None = None,
    *,
    now: datetime | None = None,
) -> Stage13DashboardArtifacts:
    """Validate Stage 13A monitoring and Stage 13B stress bundles independently."""
    risk_directory = RISK_MONITORING_RESULTS_DIR if risk_directory is None else risk_directory
    stress_directory = STRESS_TESTING_RESULTS_DIR if stress_directory is None else stress_directory
    current = now or datetime.now(timezone.utc)
    risk_paths = (
        risk_directory / "daily_risk_monitoring.csv",
        risk_directory / "risk_summary.json",
        risk_directory / "metadata.json",
    )
    stress_paths = (
        stress_directory / "scenario_results.csv",
        stress_directory / "metadata.json",
    )
    risk_result = _load_stage13_risk_bundle(risk_paths, now=current)
    stress_result = _load_stage13_stress_bundle(stress_paths, now=current)

    if len(risk_result) == 5:
        monitoring, summary, risk_metadata, risk_status, risk_message = risk_result
    else:
        monitoring = summary = risk_metadata = None
        risk_status, risk_message = risk_result
    if len(stress_result) == 4:
        scenarios, stress_metadata, stress_status, stress_message = stress_result
    else:
        scenarios = stress_metadata = None
        stress_status, stress_message = stress_result

    statuses = (risk_status, stress_status)
    if "incomplete" in statuses:
        status = "incomplete"
        message = " | ".join(
            f"{name}: {detail}"
            for name, state, detail in (
                ("Stage 13A", risk_status, risk_message),
                ("Stage 13B", stress_status, stress_message),
            )
            if state == "incomplete"
        )
    elif "missing" in statuses:
        status = "missing"
        message = " | ".join(
            f"{name}: {detail}"
            for name, state, detail in (
                ("Stage 13A", risk_status, risk_message),
                ("Stage 13B", stress_status, stress_message),
            )
            if state == "missing"
        )
    elif "stale" in statuses:
        status = "stale"
        message = "One or more Stage 13 bundles use data or files older than 30 days."
    else:
        status = "ready"
        message = "Stage 13A monitoring and Stage 13B stress artifacts loaded."
    return Stage13DashboardArtifacts(
        monitoring,
        summary,
        risk_metadata,
        scenarios,
        stress_metadata,
        status,
        message,
        risk_status,
        risk_message,
        stress_status,
        stress_message,
    )


def _load_stage13_risk_bundle(
    paths: tuple[Path, Path, Path], *, now: datetime
) -> tuple[str, str] | tuple[pd.DataFrame, dict[str, Any], dict[str, Any], str, str]:
    labels = ("daily_risk_monitoring.csv", "risk_summary.json", "metadata.json")
    missing = [label for path, label in zip(paths, labels, strict=True) if not path.is_file()]
    if missing:
        return "missing", "Missing files: " + ", ".join(missing) + "."
    try:
        monitoring = pd.read_csv(paths[0], parse_dates=["date"], index_col="date")
        summary = json.loads(paths[1].read_text(encoding="utf-8"))
        metadata = json.loads(paths[2].read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get("artifact_schema_version") != 1 or metadata.get("experiment") != "Stage 13A trailing historical risk monitoring":
            raise ValueError("metadata is missing the supported schema version or Stage 13A experiment identifier")
        if not isinstance(summary, dict):
            raise ValueError("risk summary must be a JSON object")
        configuration = metadata.get("risk_configuration")
        data_metadata = metadata.get("data")
        if not isinstance(configuration, dict) or not isinstance(data_metadata, dict):
            raise ValueError("metadata is missing risk_configuration or data lineage")
        levels = [int(round(float(level) * 100)) for level in configuration["confidence_levels"]]
        if not levels:
            raise ValueError("risk metadata contains no confidence levels")
        volatility_column = f"realised_volatility_{int(configuration['realised_volatility_window'])}d_annualised_pct"
        required = {"log_return_pct", "realised_loss_pct", volatility_column, "drawdown_pct"}
        for level in levels:
            required.update({
                f"historical_var_{level}_pct",
                f"historical_es_{level}_pct",
                f"historical_breach_{level}",
            })
        if not isinstance(monitoring.index, pd.DatetimeIndex) or monitoring.empty or monitoring.index.hasnans or monitoring.index.has_duplicates or not monitoring.index.is_monotonic_increasing:
            raise ValueError("monitoring dates must be present, unique, and chronological")
        if not required.issubset(monitoring.columns):
            raise ValueError("monitoring columns do not match the Stage 13A schema")
        if np.isinf(monitoring.select_dtypes(include=["number"]).to_numpy(dtype="float64")).any():
            raise ValueError("monitoring series contain infinite values")
        if not isinstance(summary.get("latest"), dict) or not isinstance(summary.get("breaches"), dict):
            raise ValueError("risk summary is missing latest values or breach statistics")
        if not np.isfinite(float(summary["maximum_drawdown_pct"])):
            raise ValueError("risk summary contains a non-finite maximum drawdown")
        for level in levels:
            stats = summary["breaches"].get(str(level))
            if not isinstance(stats, dict) or not {"all_count", "all_rate", "recent_count", "recent_rate", "recent_observations"}.issubset(stats):
                raise ValueError(f"risk summary is missing {level}% breach statistics")
        if monitoring.index[0].date().isoformat() != summary["start"] or monitoring.index[-1].date().isoformat() != summary["end"]:
            raise ValueError("monitoring dates do not match risk summary")
        saved_at = min(datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc) for path in paths)
        stale = _metadata_is_stale(metadata, now=now, saved_at=saved_at)
        status = "stale" if stale else "ready"
        message = "Stage 13A results are older than 30 days; rerun the Stage 13 experiment." if stale else "Stage 13A monitoring artifacts loaded."
        return monitoring, summary, metadata, status, message
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, json.JSONDecodeError, pd.errors.ParserError) as exc:
        logger.warning("Saved Stage 13A monitoring artifacts are invalid: %s", exc)
        return "incomplete", f"Invalid Stage 13A artifacts: {exc}."


def _load_stage13_stress_bundle(
    paths: tuple[Path, Path], *, now: datetime
) -> tuple[str, str] | tuple[pd.DataFrame, dict[str, Any], str, str]:
    labels = ("scenario_results.csv", "metadata.json")
    missing = [label for path, label in zip(paths, labels, strict=True) if not path.is_file()]
    if missing:
        return "missing", "Missing files: " + ", ".join(missing) + "."
    try:
        scenarios = pd.read_csv(paths[0])
        metadata = json.loads(paths[1].read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get("artifact_schema_version") != 1 or metadata.get("experiment") != "Stage 13B historical and hypothetical portfolio stress scenarios":
            raise ValueError("metadata is missing the supported schema version or Stage 13B experiment identifier")
        required = {
            "scenario_name", "scenario_type", "scenario_start", "scenario_end", "assumptions",
            "starting_value", "loss_amount", "loss_pct", "stressed_value",
            "asset_simple_returns", "asset_contributions",
        }
        if scenarios.empty or not required.issubset(scenarios.columns):
            raise ValueError("scenario columns do not match the Stage 13B schema")
        scenario_types = set(scenarios["scenario_type"].dropna().unique())
        if scenario_types != {"historical", "hypothetical"}:
            raise ValueError("scenario results must contain historical and hypothetical scenario types")
        numeric = scenarios[["starting_value", "loss_amount", "loss_pct", "stressed_value"]].to_numpy(dtype="float64")
        if not np.isfinite(numeric).all():
            raise ValueError("scenario results contain missing or non-finite values")
        portfolio = metadata.get("portfolio")
        if not isinstance(portfolio, dict) or not {"name", "currency", "starting_value", "weights", "scope_note"}.issubset(portfolio):
            raise ValueError("metadata is missing required portfolio details")
        saved_at = min(datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc) for path in paths)
        stale = _metadata_is_stale(metadata, now=now, saved_at=saved_at)
        status = "stale" if stale else "ready"
        message = "Stage 13B results are older than 30 days; rerun the Stage 13 experiment." if stale else "Stage 13B stress artifacts loaded."
        return scenarios, metadata, status, message
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, json.JSONDecodeError, pd.errors.ParserError) as exc:
        logger.warning("Saved Stage 13B stress artifacts are invalid: %s", exc)
        return "incomplete", f"Invalid Stage 13B artifacts: {exc}."

def _render_stage13_risk_monitoring(artifacts: Stage13DashboardArtifacts | None = None) -> None:
    """Present saved rolling-risk outputs without fitting models."""
    if artifacts is None:
        artifacts = load_stage13_dashboard_artifacts()
    if not artifacts.risk_available:
        if artifacts.risk_status == "incomplete":
            st.error(artifacts.risk_message)
        elif artifacts.risk_status == "missing":
            st.info(artifacts.risk_message)
        return
    if artifacts.risk_status == "stale":
        st.warning(artifacts.risk_message)
    assert artifacts.monitoring is not None and artifacts.summary is not None
    assert artifacts.risk_metadata is not None
    frame, summary, risk_meta = artifacts.monitoring, artifacts.summary, artifacts.risk_metadata
    risk_config = risk_meta["risk_configuration"]
    volatility_name = f"realised_volatility_{risk_config['realised_volatility_window']}d_annualised_pct"
    evaluation = f"{summary['start']} to {summary['end']}"
    st.markdown("#### Rolling risk monitoring")
    st.caption(
        f"{risk_meta['data']['ticker']} · {evaluation} · source {risk_meta['data']['source']} · "
        f"{risk_meta['data']['return_metadata']['return_definition']}"
    )
    latest_vol = frame[volatility_name].dropna()
    latest_drawdown = frame["drawdown_pct"].dropna()
    risk_levels = [int(round(float(level) * 100)) for level in risk_config["confidence_levels"]]
    metric_columns = st.columns(2 + 2 * len(risk_levels), gap="small")
    metric_columns[0].metric(f"{risk_config['realised_volatility_window']}D realised vol · ann.", f"{latest_vol.iloc[-1]:.2f}%" if len(latest_vol) else "N/A")
    metric_columns[1].metric("Maximum drawdown", f"{summary['maximum_drawdown_pct']:.2f}%")
    for i, level in enumerate(risk_levels):
        metric_columns[2 + 2 * i].metric(f"Historical VaR {level}%", f"{summary['latest'].get(f'historical_var_{level}_pct', float('nan')):.2f}%")
        metric_columns[3 + 2 * i].metric(f"Expected Shortfall {level}%", f"{summary['latest'].get(f'historical_es_{level}_pct', float('nan')):.2f}%")
    from plotly.subplots import make_subplots

    chart = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, subplot_titles=("Trailing realised volatility (annualised)", "Prior-window historical VaR and Expected Shortfall"))
    chart.add_trace(go.Scatter(x=frame.index, y=frame[volatility_name], name="Realised volatility", line={"color": "#2563EB", "width": 2}), row=1, col=1)
    palette = {95: ("#2563EB", "#2563EB"), 99: ("#0D9488", "#0D9488")}
    for level in risk_levels:
        var_color, es_color = palette.get(level, ("#2563EB", "#0D9488"))
        chart.add_trace(go.Scatter(x=frame.index, y=frame[f"historical_var_{level}_pct"], name=f"VaR {level}%", line={"color": var_color, "dash": "solid" if level == 95 else "dash"}), row=2, col=1)
        chart.add_trace(go.Scatter(x=frame.index, y=frame[f"historical_es_{level}_pct"], name=f"ES {level}% · dotted", line={"color": es_color, "dash": "dot" if level == 95 else "dashdot", "width": 1.6}), row=2, col=1)
    chart.update_yaxes(title_text="Annualised volatility (%)", row=1, col=1)
    chart.update_yaxes(title_text="Loss threshold (% log return)", row=2, col=1)
    _style_plotly_figure(chart, height=560, margin={"l": 10, "r": 10, "t": 45, "b": 10}, legend={"orientation": "h", "y": 1.04})
    st.plotly_chart(chart, use_container_width=True, config={"displaylogo": False})

    breach_rows = []
    for level in risk_levels:
        stats = summary["breaches"][str(level)]
        breach_series = frame[f"historical_breach_{level}"].dropna().astype(bool).to_numpy()
        tail_probability = 1.0 - level / 100.0
        coverage_test = kupiec_pof(breach_series, tail_probability)
        independence_test = christoffersen_independence(breach_series, tail_probability)
        conditional_test = christoffersen_conditional_coverage(breach_series, tail_probability)
        breach_rows.append({
            "Confidence": f"{level}%",
            "All-period breaches": stats["all_count"],
            "All-period rate": f"{stats['all_rate']:.2%}",
            "Expected rate": f"{tail_probability:.2%}",
            "Kupiec p": f"{coverage_test.p_value:.4f}",
            "Independence p": f"{independence_test.p_value:.4f}",
            "Conditional coverage p": f"{conditional_test.p_value:.4f}",
            "Recent breaches": stats["recent_count"],
            "Recent rate": f"{stats['recent_rate']:.2%}",
            "Recent valid observations": stats["recent_observations"],
        })
    st.dataframe(pd.DataFrame(breach_rows), hide_index=True, use_container_width=True)
    st.caption(
        "Realised volatility describes trailing returns through each date. Historical VaR and Expected Shortfall use only prior returns; "
        "loss is the negative log return, VaR is its empirical confidence quantile, and ES is the average loss at or beyond VaR. "
        "Drawdown uses adjusted close versus its running peak. All-period tests use the Stage 13 rolling historical VaR breaches; Kupiec tests unconditional coverage, Christoffersen tests independence, and conditional coverage combines both. These asymptotic tests have low power for rare breaches and are descriptive for this one sample."
    )

def _render_stress_scenarios(artifacts: Stage13DashboardArtifacts | None = None) -> None:
    """Present saved Stage 13 historical and hypothetical stress scenarios."""
    if artifacts is None:
        artifacts = load_stage13_dashboard_artifacts()
    if not artifacts.stress_available:
        if artifacts.stress_status == "incomplete":
            st.error(artifacts.stress_message)
        elif artifacts.stress_status == "missing":
            st.info(artifacts.stress_message)
        return
    if artifacts.stress_status == "stale":
        st.warning(artifacts.stress_message)
    assert artifacts.scenarios is not None and artifacts.stress_metadata is not None
    stress = artifacts.scenarios
    portfolio = artifacts.stress_metadata["portfolio"]
    st.caption(
        f"{portfolio['name']} · starting value {portfolio['currency']} {portfolio['starting_value']:,.0f} · "
        f"weights {portfolio['weights']} · {portfolio['scope_note']}"
    )
    fields = ["scenario_name", "scenario_type", "scenario_start", "scenario_end", "assumptions", "starting_value", "loss_amount", "loss_pct", "stressed_value", "asset_simple_returns", "asset_contributions"]
    labels = {
        "scenario_name": "Scenario", "scenario_type": "Type", "scenario_start": "Start", "scenario_end": "End",
        "assumptions": "Assumptions", "starting_value": "Starting value", "loss_amount": "Loss", "loss_pct": "Loss (%)",
        "stressed_value": "Stressed value", "asset_simple_returns": "Asset simple returns", "asset_contributions": "Asset loss contributions",
    }
    historical = stress.loc[stress["scenario_type"] == "historical"]
    hypothetical = stress.loc[stress["scenario_type"] == "hypothetical"]
    for title, frame, color, note in (
        (
            "Historical stress windows",
            historical,
            "#DC2626",
            "Observed worst one- and five-session windows from the selected historical sample.",
        ),
        (
            "Hypothetical portfolio shocks",
            hypothetical,
            "#DC2626",
            "Deterministic what-if shocks; they carry no probability claim.",
        ),
    ):
        st.markdown(f"#### {title}")
        st.caption(note)
        st.dataframe(frame.loc[:, fields].rename(columns=labels), hide_index=True, use_container_width=True)
        chart = go.Figure(
            go.Bar(
                x=frame["scenario_name"],
                y=frame["loss_amount"],
                marker_color=color,
                hovertemplate="%{x}<br>Portfolio loss: %{y:,.0f} " + portfolio["currency"] + "<extra></extra>",
            )
        )
        chart.add_hline(y=0, line_color="#64748B", line_width=1)
        chart.update_layout(
            title=f"{title} · portfolio impact",
            xaxis={"tickangle": -25},
            yaxis_title=f"Loss ({portfolio['currency']})",
        )
        _style_plotly_figure(chart, height=350, margin={"l": 18, "r": 16, "t": 52, "b": 80})
        st.plotly_chart(chart, use_container_width=True, config={"displaylogo": False})
    st.caption(
        "Portfolio impact assumes fully invested long-only buy-and-hold weights and excludes fees, "
        "cash flows, leverage and rebalancing."
    )


def load_forecast_dashboard_artifacts(
    directory: Path | None = None,
    *,
    now: datetime | None = None,
) -> ForecastDashboardArtifacts:
    """Load and validate saved model forecasts without fitting any models."""
    directory = ADVANCED_FORECAST_RESULTS_DIR if directory is None else Path(directory)
    paths = (directory / "daily_forecasts.csv", directory / "evaluation_metrics.csv", directory / "metadata.json")
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        return ForecastDashboardArtifacts(
            None,
            None,
            None,
            "missing",
            "Stage 12A results are missing required file(s): " + ", ".join(missing) + ".",
        )
    try:
        forecasts = pd.read_csv(paths[0], parse_dates=["date"], index_col="date")
        metrics = pd.read_csv(paths[1])
        metadata = json.loads(paths[2].read_text(encoding="utf-8"))
        required_forecasts = {"actual", "XGBoost recursive", "ARIMA(1,1,0)", "SARIMA(1,1,0)(1,0,0,5)", "HoltWinters(trend=add)"}
        required_metrics = {"model_name", "rmse", "mae", "mape"}
        if not required_forecasts.issubset(forecasts.columns) or not required_metrics.issubset(metrics.columns):
            raise ValueError("forecast or metric columns do not match the Stage 12A schema")
        if (
            not isinstance(forecasts.index, pd.DatetimeIndex)
            or forecasts.empty or forecasts.index.hasnans
            or forecasts.index.has_duplicates or not forecasts.index.is_monotonic_increasing
        ):
            raise ValueError("forecast dates must be present, unique, and chronological")
        if not np.isfinite(forecasts.to_numpy(dtype="float64")).all():
            raise ValueError("forecast values contain missing or non-finite values")
        if not required_metrics.issubset(set(metrics.columns)) or metrics.empty:
            raise ValueError("evaluation metrics are empty or incomplete")
        if not isinstance(metadata, dict) or metadata.get("artifact_schema_version") != 1 or metadata.get("experiment") != "Stage 12A recursive XGBoost adjusted-close forecasting":
            raise ValueError("metadata is missing the supported schema version or Stage 12A experiment identifier")
        if not np.isfinite(metrics[["rmse", "mae", "mape"]].to_numpy(dtype="float64")).all():
            raise ValueError("evaluation metrics contain missing or non-finite values")
        expected_models = {"XGBoost recursive", "ARIMA(1,1,0)", "SARIMA(1,1,0)(1,0,0,5)", "HoltWinters(trend=add)"}
        if set(metrics["model_name"]) != expected_models:
            raise ValueError("evaluation metrics do not contain the expected model set")
        if len(forecasts) != int(metadata["evaluation"]["observations"]):
            raise ValueError("forecast row count does not match metadata")
        if forecasts.index[0].date().isoformat() != metadata["evaluation"]["start"] or forecasts.index[-1].date().isoformat() != metadata["evaluation"]["end"]:
            raise ValueError("forecast dates do not match metadata")
        current = now or datetime.now(timezone.utc)
        saved_at = datetime.fromtimestamp(paths[2].stat().st_mtime, tz=timezone.utc)
        stale = _metadata_is_stale(metadata, now=current, saved_at=saved_at)
        status = "stale" if stale else "ready"
        message = "Saved Stage 12A results are older than 30 days; rerun the experiment to refresh them." if stale else "Saved Stage 12A forecast results loaded."
        return ForecastDashboardArtifacts(forecasts, metrics, metadata, status, message)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, json.JSONDecodeError, pd.errors.ParserError) as exc:
        logger.warning("Saved Stage 12A forecast artifacts are invalid: %s", exc)
        return ForecastDashboardArtifacts(
            None,
            None,
            None,
            "incomplete",
            f"Saved Stage 12A artifacts are invalid: {exc}. Rerun scripts.run_stage12a_xgboost to rebuild the complete bundle.",
        )


def _render_forecasting(artifacts: ForecastDashboardArtifacts | None = None) -> None:
    """Present the saved Stage 12A experiment; rerenders never train models."""
    if artifacts is None:
        artifacts = load_forecast_dashboard_artifacts()
    if not artifacts.available:
        if artifacts.status == "missing":
            st.info(artifacts.message)
        else:
            st.warning(artifacts.message)
        return
    if artifacts.status == "stale":
        st.warning(artifacts.message)
    assert artifacts.forecasts is not None and artifacts.metrics is not None and artifacts.metadata is not None
    forecasts, metrics, metadata = artifacts.forecasts, artifacts.metrics, artifacts.metadata
    evaluation = metadata["evaluation"]
    st.markdown("#### Forecast comparison")
    horizon = evaluation.get("horizon_sessions")
    st.caption(
        f"{metadata['experiment']} · {evaluation['start']} to {evaluation['end']} · "
        f"{evaluation['observations']} observations · horizon {horizon if horizon is not None else 'unspecified'} sessions · "
        f"XGBoost {metadata['models']['xgboost']['version']} · recursive test forecast"
    )
    tuning = metadata["models"]["xgboost"].get("tuning")
    if isinstance(tuning, dict):
        validation_count = tuning.get("validation_observations", "unspecified")
        selected = tuning.get("selected_configuration", {})
        if isinstance(selected, dict) and {"n_estimators", "max_depth", "random_state"}.issubset(selected):
            st.caption(
                f"XGBoost tuning validation (recursive, before the final holdout): "
                f"{tuning['validation_start']} to {tuning['validation_end']} "
                f"({validation_count} sessions) · selected {selected['n_estimators']} trees, "
                f"depth {selected['max_depth']}, seed {selected['random_state']}."
            )
        else:
            st.caption(
                f"XGBoost tuning validation (recursive, before the final holdout): "
                f"{tuning['validation_start']} to {tuning['validation_end']} "
                f"({validation_count} sessions)."
            )
    st.caption(
        f"Final untouched holdout: {evaluation['start']} to {evaluation['end']} "
        f"({evaluation['observations']} sessions); excluded from candidate selection."
    )
    chart = go.Figure()
    chart.add_trace(go.Scatter(x=forecasts.index, y=forecasts["actual"], name="Actual", line={"color": "#17263D", "width": 2.2}))
    for name, color, dash in (("XGBoost recursive", "#2563EB", "solid"), ("ARIMA(1,1,0)", "#0D9488", "dash"), ("SARIMA(1,1,0)(1,0,0,5)", "#475569", "dot"), ("HoltWinters(trend=add)", "#0D9488", "dashdot")):
        chart.add_trace(go.Scatter(x=forecasts.index, y=forecasts[name], name=name, line={"color": color, "dash": dash}))
    chart.update_layout(title="Actual versus model forecasts", yaxis_title="Adjusted close price")
    _style_plotly_figure(chart, height=410, margin={"l": 10, "r": 10, "t": 72, "b": 10}, legend={"orientation": "h", "y": 1.08})
    st.plotly_chart(chart, use_container_width=True, config={"displaylogo": False})
    display = metrics.loc[:, ["model_name", "rmse", "mae", "mape"]].rename(columns={"model_name": "Model", "rmse": "RMSE", "mae": "MAE", "mape": "MAPE (%)"})
    display = display.copy()
    for column in ("RMSE", "MAE"):
        display[column] = display[column].map(lambda value: f"{value:,.2f}")
    display["MAPE (%)"] = display["MAPE (%)"].map(lambda value: f"{value:.2f}%")
    st.dataframe(display, hide_index=True, use_container_width=True)
    st.caption("RMSE and MAE use price units. MAPE is secondary and can mislead when targets are near zero. Scores describe this one held-out window only.")

    volatility_dir = Path(__file__).resolve().parent / "results" / "volatility_forecasting" / "nifty50"
    volatility_paths = (volatility_dir / "daily_forecasts.csv", volatility_dir / "summary_metrics.csv", volatility_dir / "metadata.json")
    if any(not path.is_file() for path in volatility_paths):
        st.caption("Saved Stage 9 volatility diagnostics are not available yet.")
    try:
        volatility = pd.read_csv(volatility_dir / "daily_forecasts.csv", parse_dates=["date"], index_col="date")
        volatility_metrics = pd.read_csv(volatility_dir / "summary_metrics.csv")
        volatility_metadata = json.loads((volatility_dir / "metadata.json").read_text(encoding="utf-8"))
        if not isinstance(volatility_metadata, dict) or volatility_metadata.get("artifact_schema_version") != 1 or volatility_metadata.get("experiment") != "Stage 9 expanding-window one-step-ahead volatility forecasting":
            raise ValueError("metadata does not identify the supported Stage 9 schema")
        if not isinstance(volatility.index, pd.DatetimeIndex) or volatility.index.empty or volatility.index.has_duplicates or not volatility.index.is_monotonic_increasing:
            raise ValueError("forecast dates are missing, duplicated, or out of order")
        if len(volatility) != int(volatility_metadata["evaluation"]["observations"]) or volatility.index[0].date().isoformat() != volatility_metadata["evaluation"]["start"] or volatility.index[-1].date().isoformat() != volatility_metadata["evaluation"]["end"]:
            raise ValueError("forecast dates do not match Stage 9 metadata")
        volatility_columns = {"realised_return_pct", "realised_squared_return_pct2", "garch_variance_pct2", "egarch_variance_pct2", "rolling_variance_pct2"}
        metric_columns = {"model", "observations", "qlike_mean_log_h_plus_rv_over_h", "mae_pct2", "rmse_pct2"}
        if not volatility_columns.issubset(volatility.columns) or volatility_metrics.empty or not metric_columns.issubset(volatility_metrics.columns):
            raise ValueError("forecast or summary columns do not match the Stage 9 schema")
        if not np.isfinite(volatility[list(volatility_columns)].to_numpy(dtype="float64")).all():
            raise ValueError("volatility forecast values are incomplete or non-finite")
        if not np.isfinite(volatility_metrics[["observations", "qlike_mean_log_h_plus_rv_over_h", "mae_pct2", "rmse_pct2"]].to_numpy(dtype="float64")).all():
            raise ValueError("volatility summary metrics are incomplete or non-finite")
        if not volatility.empty and {"realised_squared_return_pct2", "garch_variance_pct2", "egarch_variance_pct2", "rolling_variance_pct2"}.issubset(volatility.columns):
            st.markdown("#### Volatility forecast diagnostics")
            if _metadata_is_stale(volatility_metadata, now=datetime.now(timezone.utc), saved_at=datetime.fromtimestamp((volatility_dir / "metadata.json").stat().st_mtime, tz=timezone.utc)):
                st.warning("Saved Stage 9 volatility results are older than 30 days; rerun the experiment to refresh them.")
            st.caption("Variance forecasts versus squared daily log return (a noisy one-session realised-variance proxy); variance values and errors use percent². Separate one-step-ahead evaluation window.")
            st.dataframe(volatility_metrics.loc[:, ["model", "observations", "qlike_mean_log_h_plus_rv_over_h", "mae_pct2", "rmse_pct2"]].rename(columns={
                "model": "Model", "observations": "N", "qlike_mean_log_h_plus_rv_over_h": "Mean QLIKE (lower)", "mae_pct2": "Variance MAE (percent²)", "rmse_pct2": "Variance RMSE (percent²)"
            }), hide_index=True, use_container_width=True)
            prior_vol = volatility["realised_return_pct"].rolling(20, min_periods=20).std(ddof=1).shift(1) * np.sqrt(252)
            regimes = classify_volatility_regime(prior_vol, lookback=252, minimum_history=60)
            regime_values = volatility.assign(
                garch_squared_error=(volatility["garch_variance_pct2"] - volatility["realised_squared_return_pct2"]) ** 2,
                egarch_squared_error=(volatility["egarch_variance_pct2"] - volatility["realised_squared_return_pct2"]) ** 2,
            )
            regime_summary = summarize_by_regime(regime_values, regimes, metrics={
                "GARCH mean squared error (percent⁴)": "garch_squared_error",
                "EGARCH mean squared error (percent⁴)": "egarch_squared_error",
            })
            if not regime_summary.empty:
                st.caption("Regimes use prior-only 20-session annualised realised volatility versus its expanding 252-session historical median; early dates without 60 prior observations are omitted.")
                st.dataframe(regime_summary.rename(columns={"regime": "Prior-volatility regime", "observations": "N"}), hide_index=True, use_container_width=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, json.JSONDecodeError, pd.errors.ParserError) as exc:
        logger.warning("Saved volatility evaluation artifacts unavailable: %s", exc)
        st.warning("Saved Stage 9 volatility diagnostics are incomplete or invalid; rerun the experiment to refresh them.")


VAR_FORECAST_COLUMNS = (
    "realised_loss_pct",
    "garch_var95_pct", "egarch_var95_pct", "historical_var95_pct",
    "garch_var99_pct", "egarch_var99_pct", "historical_var99_pct",
    "garch_breach95", "egarch_breach95", "historical_breach95",
    "garch_breach99", "egarch_breach99", "historical_breach99",
)
VAR_SUMMARY_COLUMNS = (
    "method", "confidence", "breach_count", "sample_size", "observed_breach_rate",
    "expected_breach_rate", "kupiec_statistic", "kupiec_p_value",
    "christoffersen_independence_statistic", "christoffersen_independence_p_value",
    "conditional_coverage_statistic", "conditional_coverage_p_value",
)
VAR_METHODS = {
    "GARCH Normal", "EGARCH Normal", "250-return historical simulation"
}


def load_var_dashboard_artifacts(
    results_dir: Path | None = None,
    *,
    now: datetime | None = None,
) -> VaRDashboardArtifacts:
    """Read and validate saved Stage 10 files without fitting or scoring models."""
    directory = VAR_RESULTS_DIR if results_dir is None else Path(results_dir)
    forecast_path = directory / "daily_var_forecasts.csv"
    summary_path = directory / "backtest_summary.csv"
    metadata_path = directory / "metadata.json"
    missing = [path.name for path in (forecast_path, summary_path, metadata_path) if not path.is_file()]
    if missing:
        return VaRDashboardArtifacts(
            None, None, None, None, "missing",
            "Saved Stage 10 results are unavailable (missing " + ", ".join(missing) + ").",
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        forecasts = pd.read_csv(forecast_path, parse_dates=["date"], index_col="date")
        summary = pd.read_csv(summary_path)
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a JSON object")
        if metadata.get("artifact_schema_version") != 1 or metadata.get("experiment") != "Stage 10 one-day-ahead VaR forecasts and statistical backtesting":
            raise ValueError("metadata does not identify the supported Stage 10 artifact schema")
        missing_forecast = sorted(set(VAR_FORECAST_COLUMNS) - set(forecasts.columns))
        missing_summary = sorted(set(VAR_SUMMARY_COLUMNS) - set(summary.columns))
        if missing_forecast or missing_summary:
            details = []
            if missing_forecast:
                details.append("daily forecast columns: " + ", ".join(missing_forecast))
            if missing_summary:
                details.append("summary columns: " + ", ".join(missing_summary))
            raise ValueError("incomplete results (" + "; ".join(details) + ")")

        if (
            not isinstance(forecasts.index, pd.DatetimeIndex)
            or forecasts.empty
            or forecasts.index.hasnans
            or forecasts.index.has_duplicates
            or not forecasts.index.is_monotonic_increasing
        ):
            raise ValueError("forecast dates must be present, unique, and chronological")
        expected_n = int(metadata["evaluation"]["observations"])
        if expected_n != 252 or len(forecasts) != expected_n:
            raise ValueError("the Stage 10 evaluation must contain 252 forecast rows")
        if forecasts.index[0].date().isoformat() != metadata["evaluation"]["start"]:
            raise ValueError("forecast dates do not match the recorded evaluation start")
        if forecasts.index[-1].date().isoformat() != metadata["evaluation"]["end"]:
            raise ValueError("forecast dates do not match the recorded evaluation end")
        if metadata["data"]["ticker"] != "^NSEI":
            raise ValueError("saved risk artifacts are not for the expected NIFTY 50 ticker")

        numeric_forecast_columns = [column for column in VAR_FORECAST_COLUMNS if "breach" not in column]
        for column in numeric_forecast_columns:
            forecasts[column] = pd.to_numeric(forecasts[column], errors="coerce")
            if not np.isfinite(forecasts[column].to_numpy(dtype="float64")).all():
                raise ValueError(f"forecast column {column!r} contains incomplete values")
        for column in (column for column in VAR_FORECAST_COLUMNS if "breach" in column):
            normalized = forecasts[column].astype(str).str.strip().str.lower()
            if not normalized.isin({"true", "false", "1", "0"}).all():
                raise ValueError(f"breach column {column!r} contains invalid values")
            forecasts[column] = normalized.isin({"true", "1"})

        summary_confidence = pd.to_numeric(summary["confidence"], errors="coerce").round(2)
        expected_pairs = {
            (method, confidence)
            for method in VAR_METHODS
            for confidence in (0.95, 0.99)
        }
        actual_pairs = set(zip(summary["method"], summary_confidence, strict=True))
        if len(summary) != 6 or actual_pairs != expected_pairs:
            raise ValueError("backtest summary must contain 95% and 99% results for all three methods")
        if set(pd.to_numeric(summary["sample_size"], errors="coerce")) != {252}:
            raise ValueError("summary sample sizes do not match the 252-observation evaluation")
        for column in VAR_SUMMARY_COLUMNS[1:]:
            summary[column] = pd.to_numeric(summary[column], errors="coerce")
            if not np.isfinite(summary[column].to_numpy(dtype="float64")).all():
                raise ValueError(f"summary column {column!r} contains incomplete values")

        retrieval_time = pd.Timestamp(metadata["data"]["data_fetched_at_utc"]).to_pydatetime()
        if retrieval_time.tzinfo is None:
            raise ValueError("data retrieval timestamp must include a timezone")
        saved_at = datetime.fromtimestamp(metadata_path.stat().st_mtime, tz=timezone.utc)
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        if (current - retrieval_time).total_seconds() > VAR_RESULTS_STALE_AFTER.total_seconds() or (
            current - saved_at
        ).total_seconds() > VAR_RESULTS_STALE_AFTER.total_seconds():
            return VaRDashboardArtifacts(
                forecasts, summary, metadata, saved_at, "stale",
                "These saved risk results are older than 30 days; rerun the Stage 10 experiment to refresh them.",
            )
        return VaRDashboardArtifacts(
            forecasts, summary, metadata, saved_at, "ready", "Saved Stage 10 results loaded."
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, json.JSONDecodeError, pd.errors.ParserError) as exc:
        return VaRDashboardArtifacts(
            None, None, None, None, "incomplete",
            f"Saved Stage 10 artifacts are invalid: {exc}. Rerun python -m scripts.run_stage10_var_backtesting to rebuild the bundle.",
        )


def resolve_ticker(selection: str, *, custom_ticker: str = "") -> str:
    """Resolve a preset label or custom ticker into the exact provider symbol."""
    for group in ASSET_PRESETS.values():
        if selection in group:
            return group[selection]
    if selection == "Custom ticker":
        return custom_ticker.strip().upper()
    return selection.strip().upper()


def load_synopsis_data(
    loader: MarketDataLoader,
    ticker: str,
    start: date,
    end: date,
) -> SynopsisData:
    """Load and profile a request through the existing data and EDA layers."""
    request = MarketDataRequest(ticker=ticker, start=start, end=end)
    market_data = loader.load(request)
    returns = build_return_series(market_data)
    profile = build_dataset_profile(market_data, returns)
    stats = compute_return_stats(returns)
    return SynopsisData(market_data, returns, profile, stats)


@st.cache_resource(show_spinner=False)
def _get_market_data_loader() -> MarketDataLoader:
    """Keep the configured loader alive so its established local cache is reused."""
    return create_market_data_loader()


def _format_metric(value: float | None, suffix: str = "", decimals: int = 2) -> str:
    return "N/A" if value is None or not pd.notna(value) else f"{value:,.{decimals}f}{suffix}"


def _diagnostics_cache_key(returns: ReturnSeries) -> str:
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(returns.percent, index=True).to_numpy().tobytes())
    digest.update(pd.util.hash_pandas_object(returns.spans_gap, index=True).to_numpy().tobytes())
    digest.update(returns.ticker.encode("utf-8"))
    return digest.hexdigest()


@st.cache_data(show_spinner=False)
def _cached_return_diagnostics(
    _returns: ReturnSeries,
    cache_key: str,
) -> tuple[ReturnDiagnostics, Any, Any, Any]:
    """Cache existing diagnostics and plots by the selected return sample."""
    del cache_key  # Streamlit includes it in the cache key; the return object is intentionally unhashed.
    diagnostics = run_all_diagnostics(_returns)
    lags = min(40, max(1, len(_returns.percent) // 2 - 1))
    return (
        diagnostics,
        plot_acf(_returns, lags=lags),
        plot_pacf(_returns, lags=lags),
        plot_acf(_returns, lags=lags, squared=True),
    )


def _style_matplotlib_figure(figure: Any) -> None:
    """Apply the dashboard light palette to the existing diagnostic figures."""
    style_matplotlib_figure(figure)


def _price_unit(ticker: str) -> str:
    if ticker in {"^NSEI", "^BSESN", "^GSPC"}:
        return "index points"
    if ticker.endswith(".NS"):
        return "₹"
    if ticker in {"AAPL", "MSFT", "NVDA", "TSLA"}:
        return "$"
    return ""


def _apply_visual_style() -> None:
    st.markdown(
        """<style>
        :root { color-scheme: light; }
        .stApp { background: #F6F8FB; color: #17263D; }
        [data-testid="stHeader"] { background: rgba(246,248,251,.96); }
        [data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E2E8F0; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label { color: #17263D; }
        .block-container { padding: 1.25rem 2rem 2rem; max-width: 1680px; }
        h1, h2, h3, h4 { color: #17263D; letter-spacing: -.02em; }
        h1 { font-size: 1.72rem; } h2 { font-size: 1.32rem; } h3, h4 { font-size: 1.02rem; }
        [data-testid="stCaptionContainer"] { color: #64748B; }
        div[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E2E8F0;
            box-shadow: 0 2px 8px rgba(23,38,61,.03); padding: .65rem .8rem; border-radius: 10px;
            min-height: 88px; box-sizing: border-box; display: flex; flex-direction: column;
            justify-content: space-between; }
        div[data-testid="stMetricLabel"] { color: #64748B; min-height: 1.6rem; font-size: .76rem; font-weight: 550; }
        div[data-testid="stMetricValue"] { color: #17263D; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: clamp(.95rem, 1.15vw, 1.28rem); font-variant-numeric: tabular-nums; white-space: normal; overflow-wrap: anywhere; }
        div[data-testid="stMetricDelta"] { font-size: .78rem; }
        [data-testid="stSidebar"] [data-testid="stRadio"] > label { color:#64748B; font-size:.68rem;
            text-transform:uppercase; letter-spacing:.1em; font-weight:700; }
        [data-testid="stSidebar"] div[role="radiogroup"] { gap:.2rem; }
        [data-testid="stSidebar"] div[role="radiogroup"] label { padding:.48rem .58rem; border:1px solid transparent;
            border-radius:8px; color:#17263D; min-height:2.35rem; }
        [data-testid="stSidebar"] div[role="radiogroup"] label:hover { background:#FFFFFF; border-color:#E2E8F0; }
        [data-testid="stSidebar"] div[role="radiogroup"] label:focus-within { outline:2px solid #2563EB; outline-offset:1px; }
        [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background:#EFF6FF;
            border-color:#BFDBFE; color:#1D4ED8; }
        div[data-testid="stDataFrame"] { border: 1px solid #E2E8F0; border-radius: 10px; }
        .asset-symbol { color: #64748B; font-size: .95rem; }
        .status-dot { color: #0D9488; font-size: .8rem; }
        .product-header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:1rem; margin:.2rem 0 .5rem; }
        .product-title { color:#17263D; font-size:1.38rem; font-weight:750; line-height:1.15; letter-spacing:.08em; }
        .sidebar-brand { padding:.15rem 0 .7rem; margin-bottom:.6rem; border-bottom:1px solid #E2E8F0; }
        .sidebar-brand-title { color:#17263D; font-size:.95rem; font-weight:750; letter-spacing:.07em; }
        .sidebar-brand-subtitle { color:#64748B; font-size:.72rem; line-height:1.35; margin-top:.2rem; }
        [data-testid="stSidebar"] [data-testid="stForm"] { border:0; padding:0; }
        .product-subtitle { color:#64748B; font-size:.9rem; margin-top:.35rem; letter-spacing:.015em; }
        .data-status { flex:0 0 auto; border:1px solid #BFDBFE; background:#EFF6FF; color:#1D4ED8;
            border-radius:999px; padding:.45rem .8rem; font-size:.8rem; font-weight:650; }
        .metadata-strip { display:flex; flex-wrap:wrap; align-items:center; gap:.45rem .9rem; color:#64748B;
            border-top:1px solid #E2E8F0; border-bottom:1px solid #E2E8F0; padding:.65rem .1rem;
            margin:.55rem 0 .8rem; font-size:.84rem; }
        .metadata-strip strong { color:#17263D; }
        .health-line { border-radius:10px; padding:.65rem .8rem; min-height:2.7rem; line-height:1.4;
            background:#FFFFFF; border:1px solid #E2E8F0; color:#17263D; }
        .health-good { color:#0D9488; font-weight:700; margin-right:.45rem; }
        .health-clear { color:#0D9488; font-weight:700; margin-right:.45rem; }
        .health-attention { color:#92400E; font-weight:700; margin-right:.45rem; }
        .section-heading { margin:.7rem 0 .1rem; color:#17263D; font-size:1.28rem; font-weight:700; letter-spacing:-.02em; }
        .section-context { margin:0 0 .85rem; color:#64748B; font-size:.88rem; }
        .section-kicker { margin:1rem 0 .45rem; color:#64748B; font-size:.68rem; font-weight:700;
            letter-spacing:.11em; text-transform:uppercase; }
        @media (max-width: 900px) { .block-container { padding: 1rem .85rem 1.5rem; }
            .product-header { align-items:flex-start; flex-direction:column; } }
        </style>""",
        unsafe_allow_html=True,
    )


def _price_figure(data: SynopsisData) -> go.Figure:
    frame = data.market_data.prices
    unit = _price_unit(data.profile.ticker)
    fig = go.Figure(
        go.Scatter(
            x=frame.index,
            y=frame["close"],
            mode="lines",
            name="Close",
            line={"color": "#2563EB", "width": 2.1},
            hovertemplate=(
                "%{x|%d %b %Y}<br>Close: %{y:,.2f} " + unit + "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=f"{data.profile.ticker} · Historical price",
        xaxis_title=None,
        yaxis_title=f"Price ({unit or 'units'})",
        height=360,
        margin={"l": 18, "r": 16, "t": 48, "b": 22},
        hovermode="x unified",
        xaxis={"rangeslider": {"visible": False}},
        yaxis={"fixedrange": False},
    )
    return _style_plotly_figure(fig, height=360)


def _returns_figure(data: SynopsisData) -> go.Figure:
    values = data.returns.percent
    fig = go.Figure(
        go.Bar(
            x=values.index,
            y=values,
            name="Daily log return",
            marker={
                "color": ["#DC2626" if value < 0 else "#0D9488" for value in values],
                "line": {"width": 0},
            },
            hovertemplate="%{x|%d %b %Y}<br>Return: %{y:.3f}%<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_color="#64748B", line_width=1)
    fig.update_layout(bargap=0.04, hovermode="closest")
    fig.update_yaxes(ticksuffix="%", tickformat=".1f", zeroline=True, zerolinewidth=1.2, zerolinecolor="#17263D")
    return _chart_layout(fig, "Daily log returns", "Log return (%)", height=360)


def _rolling_volatility_figure(
    data: SynopsisData, metrics: DashboardMetrics | None = None
) -> go.Figure:
    metrics = metrics or calculate_dashboard_metrics(data.market_data, data.returns)
    fig = go.Figure(
        go.Scatter(
            x=metrics.rolling_volatility_series_pct.index,
            y=metrics.rolling_volatility_series_pct,
            mode="lines",
            name="20-session volatility",
            line={"color": "#0D9488", "width": 1.8},
            hovertemplate="%{x|%d %b %Y}<br>Annualised volatility: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_yaxes(ticksuffix="%", tickformat=".1f")
    return _chart_layout(fig, "Rolling volatility · 20 sessions", "Annualised volatility (%)", height=360)


def _drawdown_figure(data: SynopsisData, metrics: DashboardMetrics | None = None) -> go.Figure:
    metrics = metrics or calculate_dashboard_metrics(data.market_data, data.returns)
    fig = go.Figure(
        go.Scatter(
            x=metrics.drawdown_series_pct.index,
            y=metrics.drawdown_series_pct,
            mode="lines",
            name="Drawdown",
            fill="tozeroy",
            line={"color": "#DC2626", "width": 1.5},
            fillcolor="rgba(220,38,38,.10)",
            hovertemplate="%{x|%d %b %Y}<br>Drawdown: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_color="#64748B", line_width=0.9)
    fig.update_yaxes(ticksuffix="%", tickformat=".1f")
    return _chart_layout(fig, "Historical drawdown", "Peak-to-trough drawdown (%)", height=360)


def _distribution_figure(data: SynopsisData) -> go.Figure:
    values = data.returns.percent.to_numpy()
    fig = go.Figure(
        go.Histogram(
            x=values,
            nbinsx=60,
            histnorm="probability density",
            name="Empirical distribution",
            marker_color="#0D9488",
            opacity=0.72,
            hovertemplate="Return: %{x:.3f}%<br>Density: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=data.stats.mean_pct, line_dash="dash", line_color="#475569", annotation_text="Mean")
    return _chart_layout(fig, "Daily return distribution", "Daily log return (%)", height=300)


def _chart_layout(fig: go.Figure, title: str, y_title: str, *, height: int) -> go.Figure:
    fig.update_layout(
        title=title,
        xaxis_title=None,
        yaxis_title=y_title,
        height=height,
        margin={"l": 18, "r": 14, "t": 46, "b": 18},
        hovermode="x unified",
        showlegend=False,
    )
    return _style_plotly_figure(fig, height=height)


def _render_statistical_diagnostics(returns: ReturnSeries) -> None:
    st.markdown("#### Stationarity, autocorrelation & volatility-clustering tests")
    try:
        with st.spinner("Running the existing return-series diagnostic tests..."):
            diagnostics, acf_figure, pacf_figure, squared_acf_figure = _cached_return_diagnostics(
                returns,
                _diagnostics_cache_key(returns),
            )
    except StatisticsError as exc:
        st.warning(f"Statistical diagnostics are unavailable for this sample: {exc}")
        return

    st.caption(
        f"Tests use percent-scale log returns and the existing default gap policy. "
        f"{diagnostics.n_gap_flagged} gap-flagged observation(s) were retained in this sample. "
        "A p-value below 0.05 rejects the listed null hypothesis; results describe this sample only."
    )
    groups = (
        ("Stationarity diagnostics", (diagnostics.adf, diagnostics.kpss)),
        ("Return autocorrelation", (diagnostics.ljung_box_returns,)),
        ("ARCH effects & volatility clustering", (diagnostics.ljung_box_squared, diagnostics.arch_lm)),
    )
    for heading, results in groups:
        st.markdown(f"#### {heading}")
        rows = [{
            "Test": result.test_name,
            "Statistic": f"{result.statistic:.4f}",
            "p-value": _format_metric(result.p_value, decimals=4),
            "Lags": result.lags_used if result.lags_used is not None else "—",
            "Observations": result.n_observations,
            "Conclusion at 5%": "Reject null" if result.rejects_null else "Fail to reject",
        } for result in results]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        for result in results:
            with st.expander(result.test_name):
                st.markdown(f"**Null hypothesis:** {result.null_hypothesis}")
                st.write(result.interpretation)
                for note in result.notes:
                    st.caption(note)

    _style_matplotlib_figure(acf_figure)
    _style_matplotlib_figure(pacf_figure)
    _style_matplotlib_figure(squared_acf_figure)
    st.markdown("#### ACF & PACF views")
    first, second = st.columns(2, gap="medium")
    with first:
        st.pyplot(acf_figure, use_container_width=True)
    with second:
        st.pyplot(pacf_figure, use_container_width=True)
    st.markdown("#### Squared-return autocorrelation")
    st.pyplot(squared_acf_figure, use_container_width=True)
    st.caption("The squared-return ACF is descriptive; ARCH-LM and Ljung–Box on squared returns are the formal tests.")


def _style_plotly_figure(
    fig: go.Figure,
    *,
    height: int | None = None,
    margin: dict | None = None,
    **layout: object,
) -> go.Figure:
    """Apply the shared light analytical theme to dashboard Plotly charts."""
    return style_plotly_figure(fig, height=height, margin=margin, **layout)


def _render_risk_backtesting(
    selected_ticker: str,
    stage13_artifacts: Stage13DashboardArtifacts | None = None,
    var_artifacts: VaRDashboardArtifacts | None = None,
) -> None:
    """Present saved NIFTY 50 VaR artifacts; this view never runs model fits."""
    artifacts = var_artifacts or load_var_dashboard_artifacts()
    if not artifacts.available:
        if artifacts.status == "missing":
            st.info(artifacts.message)
        else:
            st.warning(artifacts.message)
        st.caption("Risk forecasts and tests are generated by the separate Stage 10 experiment.")
        return

    assert artifacts.forecasts is not None
    assert artifacts.summary is not None
    assert artifacts.metadata is not None
    metadata = artifacts.metadata
    evaluation = metadata["evaluation"]
    fetched_at = pd.Timestamp(metadata["data"]["data_fetched_at_utc"])
    st.markdown("#### Saved NIFTY 50 risk evaluation")
    if artifacts.status == "stale":
        st.warning(artifacts.message)
    st.caption(
        f"Data retrieved {fetched_at:%d %b %Y, %H:%M UTC} · "
        f"evaluation {evaluation['start']} to {evaluation['end']} "
        f"({evaluation['observations']} observations) · "
        f"evaluation artifacts saved {artifacts.artifacts_saved_at:%d %b %Y, %H:%M UTC}"
    )
    if selected_ticker != "^NSEI":
        st.info(
            "The risk results below are for NIFTY 50 (^NSEI); the selected exploratory asset is "
            f"{html.escape(selected_ticker)}."
        )

    st.markdown(
        "One-day VaR is shown as a positive loss threshold. A breach occurs when the realised loss "
        "is greater than that threshold. The lines compare realised losses with 95% and 99% VaR; "
        "crosses mark breach dates."
    )
    figure = plot_var_forecasts_interactive(
        artifacts.forecasts,
        title=f"NIFTY 50 realised losses and VaR · {evaluation['start']} to {evaluation['end']}",
    )
    st.plotly_chart(figure, use_container_width=True, config={"displaylogo": False})

    st.markdown("#### Backtest comparison")
    display = artifacts.summary.loc[:, [
        "method", "confidence", "breach_count", "observed_breach_rate", "expected_breach_rate",
        "kupiec_statistic", "kupiec_p_value",
        "christoffersen_independence_statistic", "christoffersen_independence_p_value",
        "conditional_coverage_statistic", "conditional_coverage_p_value",
    ]].rename(columns={
        "method": "Method",
        "confidence": "Confidence",
        "breach_count": "Breaches",
        "observed_breach_rate": "Observed rate",
        "expected_breach_rate": "Expected rate",
        "kupiec_statistic": "Kupiec LR",
        "kupiec_p_value": "Kupiec p",
        "christoffersen_independence_statistic": "Independence LR",
        "christoffersen_independence_p_value": "Independence p",
        "conditional_coverage_statistic": "Conditional coverage LR",
        "conditional_coverage_p_value": "Conditional coverage p",
    }).copy()
    display["Confidence"] = display["Confidence"].map(lambda value: f"{value:.0%}")
    display["Observed rate"] = display["Observed rate"].map(lambda value: f"{value:.2%}")
    display["Expected rate"] = display["Expected rate"].map(lambda value: f"{value:.2%}")
    for column in ("Kupiec LR", "Independence LR", "Conditional coverage LR"):
        display[column] = display[column].map(lambda value: f"{value:.3f}")
    for column in ("Kupiec p", "Independence p", "Conditional coverage p"):
        display[column] = display[column].map(lambda value: f"{value:.4f}")
    st.dataframe(display, hide_index=True, use_container_width=True)
    st.caption(
        "Kupiec tests unconditional breach frequency; Christoffersen independence tests breach clustering; "
        "conditional coverage tests both. At α = 0.05, p < 0.05 rejects the stated null. "
        "Failing to reject a null does not prove that a VaR method is valid."
    )
    st.warning(
        "These results describe one historical 252-observation evaluation period and do not guarantee future risk performance. "
        "At 99% confidence only about 2.52 breaches are expected in 252 observations, so backtests have limited statistical power."
    )
    stage13 = stage13_artifacts or load_stage13_dashboard_artifacts()
    if stage13.risk_available and stage13.monitoring is not None and stage13.risk_metadata is not None:
        risk_frame = stage13.monitoring
        risk_config = stage13.risk_metadata["risk_configuration"]
        st.markdown("#### Historical VaR and Expected Shortfall joint score")
        es_rows = []
        for confidence in risk_config["confidence_levels"]:
            level = int(round(float(confidence) * 100))
            valid = risk_frame[["realised_loss_pct", f"historical_var_{level}_pct", f"historical_es_{level}_pct"]].dropna()
            if valid.empty:
                continue
            scores = fz0_var_es_score(valid["realised_loss_pct"], valid[f"historical_var_{level}_pct"], valid[f"historical_es_{level}_pct"], 1.0 - float(confidence))
            es_rows.append({"Confidence": f"{level}%", "N": len(valid), "FZ0 joint score (lower)": float(np.mean(scores)), "Evaluation": f"{valid.index[0].date()} to {valid.index[-1].date()}"})
        if es_rows:
            st.dataframe(pd.DataFrame(es_rows), hide_index=True, use_container_width=True)
            st.caption("FZ0 is a joint scoring rule for positive loss VaR and ES forecasts. Scores assess the Stage 13 rolling historical method and are not directly comparable with price or variance forecast errors.")


def _render_dashboard(data: SynopsisData) -> None:
    profile, stats = data.profile, data.stats
    metrics = calculate_dashboard_metrics(data.market_data, data.returns)
    ticker = profile.ticker
    unit = _price_unit(ticker)
    ticker_text = html.escape(ticker)
    market_name = next((name for name, assets in ASSET_PRESETS.items() if ticker in assets.values()), "Custom market")
    source_text = html.escape(profile.source.replace("_", " ").title())
    cache_status = "cached" if profile.from_cache else "updated"

    st.markdown(
        f"""<div class="product-header">
          <div><div class="product-title">VOLATILITY / RISK ENGINE</div>
          <div class="product-subtitle">Quantitative Market Intelligence &amp; Risk Analytics</div></div>
          <div class="data-status">&#9679; {market_name} &middot; {source_text} data &middot; {cache_status}</div>
        </div>
        <div class="metadata-strip">
          <strong>{ticker_text}</strong><span>Latest observation {profile.last_price_date:%d %b %Y}</span>
          <span>{html.escape(profile.frequency)} frequency</span>
          <span>Coverage {profile.first_price_date:%d %b %Y} to {profile.last_price_date:%d %b %Y}</span>
          <span>{profile.price_observations:,} price observations</span>
          <span>Data fetched {profile.fetched_at:%d %b %Y, %H:%M UTC}</span>
        </div>""",
        unsafe_allow_html=True,
    )

    if profile.price_observations < MIN_SYNOPSIS_OBSERVATIONS:
        st.warning(
            f"Short sample: {profile.price_observations} price observations "
            "(500 recommended for this synopsis)."
        )

    sections = [
        "Market Overview",
        "Statistical Analysis",
        "Forecast Lab",
        "Risk & Backtesting",
        "Stress Testing",
        "Data & Diagnostics",
    ]
    st.sidebar.markdown("### ANALYTICS")
    section = st.sidebar.radio(
        "Analysis section", sections, label_visibility="collapsed", key="dashboard_section"
    )
    context = {
        "Market Overview": "Price action, realized volatility, returns and drawdown for the selected sample.",
        "Statistical Analysis": "Distribution shape and statistical properties of daily log returns.",
        "Forecast Lab": "Saved out-of-sample price forecasts and model evaluation results.",
        "Risk & Backtesting": "Saved VaR forecasts, breach tests and rolling risk monitoring.",
        "Stress Testing": "Saved historical and hypothetical portfolio stress scenarios.",
        "Data & Diagnostics": "Sample quality, diagnostic tests and saved-artifact validation status.",
    }
    st.markdown(f"<div class='section-heading'>{html.escape(section)}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='section-context'>{context[section]}</div>", unsafe_allow_html=True)

    if section == "Market Overview":
        st.markdown("<div class='section-kicker'>Selected asset snapshot</div>", unsafe_allow_html=True)
        kpis = st.columns(4, gap="small")
        price_suffix = f" {unit}" if unit else ""
        kpis[0].metric("Latest price", _format_metric(metrics.latest_price, price_suffix, 2))
        kpis[1].metric(
            "Last completed daily return",
            _format_metric(metrics.latest_completed_return_pct, "%", 3),
            help=(f"Observation date: {metrics.latest_completed_return_date}"
                  if metrics.latest_completed_return_date else "No completed return is available."),
        )
        kpis[2].metric(
            "20-session realised volatility · annualised",
            _format_metric(metrics.rolling_volatility_20_pct, "%", 2),
        )
        kpis[3].metric(
            "Maximum drawdown · selected sample",
            _format_metric(metrics.maximum_drawdown_pct, "%", 2),
        )
        stage13 = load_stage13_dashboard_artifacts()
        if stage13.risk_available and stage13.summary is not None:
            st.markdown("<div class='section-kicker'>Saved NIFTY 50 risk snapshot</div>", unsafe_allow_html=True)
            st.caption(
                f"Stage 13A · {stage13.summary['start']} to {stage13.summary['end']} · "
                "rolling historical risk"
            )
            latest_risk = stage13.summary["latest"]
            risk_kpis = st.columns(4, gap="small")
            risk_kpis[0].metric("NIFTY 50 VaR 95%", _format_metric(latest_risk.get("historical_var_95_pct"), "%", 2))
            risk_kpis[1].metric("NIFTY 50 ES 95%", _format_metric(latest_risk.get("historical_es_95_pct"), "%", 2))
            risk_kpis[2].metric("NIFTY 50 VaR 99%", _format_metric(latest_risk.get("historical_var_99_pct"), "%", 2))
            risk_kpis[3].metric("NIFTY 50 ES 99%", _format_metric(latest_risk.get("historical_es_99_pct"), "%", 2))
        st.markdown("<div class='section-kicker'>Market behaviour</div>", unsafe_allow_html=True)
        st.plotly_chart(
            _price_figure(data), use_container_width=True,
            config={"displaylogo": False, "scrollZoom": True},
        )
        st.plotly_chart(
            _rolling_volatility_figure(data, metrics), use_container_width=True,
            config={"displaylogo": False},
        )
        st.plotly_chart(_returns_figure(data), use_container_width=True, config={"displaylogo": False})
        st.plotly_chart(
            _drawdown_figure(data, metrics), use_container_width=True,
            config={"displaylogo": False},
        )

    elif section == "Statistical Analysis":
        st.markdown("<div class='section-kicker'>Return distribution</div>", unsafe_allow_html=True)
        st.plotly_chart(_distribution_figure(data), use_container_width=True, config={"displaylogo": False})
        stats_cols = st.columns(4, gap="small")
        stats_cols[0].metric("Observations", f"{stats.count:,}")
        stats_cols[1].metric("Mean / median", f"{stats.mean_pct:.3f}% / {stats.median_pct:.3f}%")
        stats_cols[2].metric("Standard deviation", f"{stats.std_pct:.3f}%")
        stats_cols[3].metric("Skew / excess kurtosis", f"{stats.skewness:.2f} / {stats.excess_kurtosis:.2f}")
        st.caption(f"Observed range: {stats.minimum_pct:.2f}% to {stats.maximum_pct:.2f}% · Daily log returns")
        _render_statistical_diagnostics(data.returns)

    elif section == "Forecast Lab":
        _render_forecasting(load_forecast_dashboard_artifacts())

    elif section == "Risk & Backtesting":
        stage13 = load_stage13_dashboard_artifacts()
        _render_risk_backtesting(ticker, stage13, load_var_dashboard_artifacts())
        _render_stage13_risk_monitoring(stage13)

    elif section == "Stress Testing":
        _render_stress_scenarios(load_stage13_dashboard_artifacts())

    elif section == "Data & Diagnostics":
        var_artifact = load_var_dashboard_artifacts()
        stage13 = load_stage13_dashboard_artifacts()
        forecast_artifact = load_forecast_dashboard_artifacts()
        q = profile.quality
        st.markdown("<div class='section-kicker'>Dataset profile & data health</div>", unsafe_allow_html=True)
        st.caption(
            f"{profile.ticker} · {profile.frequency} data · "
            f"{profile.first_price_date:%d %b %Y} to {profile.last_price_date:%d %b %Y}"
        )
        health = st.columns(3, gap="small")
        health[0].metric("Price observations", f"{profile.price_observations:,}")
        health[1].metric("Return observations", f"{profile.return_observations:,}")
        health[2].metric("Gap-flagged returns", q.gap_flagged_returns)
        quality = st.columns(3, gap="small")
        quality[0].metric("Missing closes removed", q.missing_close_rows)
        quality[1].metric("Duplicate timestamps", q.duplicate_timestamps)
        quality[2].metric("Missing closes remaining", 0)

        good, attention = st.columns(2, gap="small")
        with good:
            good.markdown(
                f"<div class='health-line'><span class='health-good'>GOOD</span>"
                f"{q.duplicate_timestamps} duplicate timestamps · 0 missing closes remaining</div>",
                unsafe_allow_html=True,
            )
        provisional_note = (
            f"Latest bar {q.provisional_bar} may be provisional "
            f"({'excluded from returns' if q.provisional_bar_excluded else 'included in returns'})"
            if q.provisional_bar else "No latest bar flagged as provisional"
        )
        has_attention = bool(q.gap_flagged_returns or q.provisional_bar)
        attention_label = "ATTENTION" if has_attention else "CLEAR"
        attention_class = "health-attention" if has_attention else "health-clear"
        with attention:
            attention.markdown(
                f"<div class='health-line'><span class='{attention_class}'>{attention_label}</span>"
                f"{q.gap_flagged_returns} gap-flagged returns · {html.escape(provisional_note)}</div>",
                unsafe_allow_html=True,
            )
        st.caption("Gap-spanning returns are retained and flagged for review; they are not treated as missing observations.")

        st.markdown("<div class='section-kicker'>Stage 10 VaR artifact</div>", unsafe_allow_html=True)
        if var_artifact.status == "missing":
            st.info(var_artifact.message)
        elif var_artifact.status == "incomplete":
            st.error(var_artifact.message)
        elif var_artifact.status == "stale":
            st.warning(var_artifact.message)
        else:
            st.success("Stage 10 VaR forecasts and backtest results passed schema and data checks.")
            assert var_artifact.metadata is not None
            evaluation = var_artifact.metadata["evaluation"]
            st.caption(
                f"{evaluation['start']} to {evaluation['end']} · "
                f"{evaluation['observations']} evaluation observations · "
                f"artifacts saved {var_artifact.artifacts_saved_at:%d %b %Y, %H:%M UTC}"
            )
        st.markdown("<div class='section-kicker'>Stage 13A rolling risk monitoring</div>", unsafe_allow_html=True)
        if stage13.risk_status == "ready":
            st.success(stage13.risk_message)
        elif stage13.risk_status == "stale":
            st.warning(stage13.risk_message)
        elif stage13.risk_status == "incomplete":
            st.error(stage13.risk_message)
        else:
            st.info(stage13.risk_message)
        if stage13.risk_available:
            assert stage13.risk_metadata is not None and stage13.summary is not None
            st.caption(
                f"{stage13.risk_metadata['data']['ticker']} · "
                f"{stage13.summary['start']} to {stage13.summary['end']}"
            )
        st.markdown("<div class='section-kicker'>Stage 13B stress testing</div>", unsafe_allow_html=True)
        if stage13.stress_status == "ready":
            st.success(stage13.stress_message)
        elif stage13.stress_status == "stale":
            st.warning(stage13.stress_message)
        elif stage13.stress_status == "incomplete":
            st.error(stage13.stress_message)
        else:
            st.info(stage13.stress_message)
        if stage13.stress_available:
            assert stage13.stress_metadata is not None
            st.caption(
                f"{stage13.stress_metadata['data']['ticker']} · "
                f"{len(stage13.scenarios)} saved scenarios"
            )
        st.markdown("<div class='section-kicker'>Saved forecast artifact</div>", unsafe_allow_html=True)
        if forecast_artifact.status == "missing":
            st.info(forecast_artifact.message)
        elif forecast_artifact.status == "incomplete":
            st.error(forecast_artifact.message)
        elif forecast_artifact.status == "stale":
            st.warning(forecast_artifact.message)
        else:
            st.success("Stage 12A forecast artifacts passed schema and data checks.")
            assert forecast_artifact.metadata is not None
            forecast_evaluation = forecast_artifact.metadata["evaluation"]
            st.caption(
                f"{forecast_evaluation['start']} to {forecast_evaluation['end']} · "
                f"{forecast_evaluation['observations']} held-out sessions"
            )


def main() -> None:
    """Render the market analytics dashboard."""
    st.set_page_config(page_title=f"{APP_TITLE} · Market Risk Engine", layout="wide")
    _apply_visual_style()
    try:
        settings = get_settings()
        configure_logging(settings.logging)
    except ConfigurationError as exc:
        logger.error("Invalid configuration: %s", exc)
        st.error("Application configuration is invalid.")
        st.stop()

    configured_group = next(
        (name for name, assets in ASSET_PRESETS.items() if settings.data.ticker in assets.values()),
        "Custom",
    )
    market_options = ["India", "United States", "Custom"]
    st.sidebar.markdown(
        """<div class="sidebar-brand">
          <div class="sidebar-brand-title">V / R ENGINE</div>
          <div class="sidebar-brand-subtitle">Market intelligence<br>Volatility &amp; risk analytics</div>
        </div>""",
        unsafe_allow_html=True,
    )
    with st.sidebar.form("market_controls"):
        st.markdown("## Market controls")
        group = st.selectbox("Market", market_options, index=market_options.index(configured_group))
        if group == "Custom":
            selection = "Custom ticker"
            custom_ticker = st.text_input("Ticker symbol", value=settings.data.ticker)
        else:
            choices = list(ASSET_PRESETS[group])
            symbols = list(ASSET_PRESETS[group].values())
            default_ticker = settings.data.ticker
            if default_ticker not in symbols:
                default_ticker = DEFAULT_SYNOPSIS_TICKER if group == "India" else symbols[0]
            default_index = symbols.index(default_ticker)
            selection = st.selectbox("Asset", choices, index=default_index)
            custom_ticker = ""
        ticker = resolve_ticker(selection, custom_ticker=custom_ticker)
        date_range = st.date_input(
            "Historical period",
            value=(settings.data.start_date, date.today()),
            min_value=date(1900, 1, 1),
            max_value=date.today(),
        )
        submitted = st.form_submit_button("Load market data", type="primary", use_container_width=True)

    if submitted:
        if not ticker:
            st.sidebar.error("Enter a ticker symbol.")
        elif not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
            st.sidebar.error("Select both a start date and an end date.")
        elif date_range[0] >= date_range[1]:
            st.sidebar.error("The start date must be earlier than the end date.")
        else:
            try:
                with st.spinner(f"Loading {ticker}…"):
                    st.session_state["market_dashboard_data"] = load_synopsis_data(
                        _get_market_data_loader(), ticker, date_range[0], date_range[1]
                    )
            except (DataError, PreprocessingError) as exc:
                logger.warning("Dashboard data load failed for %s: %s", ticker, exc)
                st.error(f"Unable to load {ticker}. Check the symbol, date range, or data connection.")

    data = st.session_state.get("market_dashboard_data")
    if data is None:
        st.title("Volatility Analytics")
        st.markdown("### Market Risk Engine")
        st.info("Select an asset and date range in Market controls to view its historical profile.")
    else:
        _render_dashboard(data)


if __name__ == "__main__":
    main()
