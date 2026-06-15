"""Iterative time series forecasting using Polars and DuckDB.

calculate_iteration_metrics replaces sklearn.metrics.mean_squared_error with DuckDB SQL.
"""

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import polars as pl


def iterative_forecast(
    data: pl.Series, n_iterations: int = 5, horizon: int = 10
) -> list[np.ndarray]:
    """Extend the series iteratively; each pass appends a noisy copy of its tail."""
    rng = np.random.default_rng(0)
    forecasts = []
    current = data
    for _ in range(n_iterations):
        tail = current.tail(horizon).to_numpy()
        forecast = tail + rng.normal(0, 0.1, horizon)
        forecasts.append(forecast)
        current = pl.concat([current, pl.Series(current.name, forecast)])

    return forecasts


def calculate_iteration_metrics(
    forecasts: list[np.ndarray], actual: np.ndarray
) -> list[dict]:
    """MSE per iteration — computed via DuckDB, no sklearn needed."""
    metrics = []
    for i, forecast in enumerate(forecasts):
        n = min(len(forecast), len(actual))
        df = pl.DataFrame(
            {
                "actual": actual[:n].tolist(),
                "predicted": forecast[:n].tolist(),
            }
        )
        mse = duckdb.sql(
            "SELECT AVG(POWER(actual - predicted, 2)) AS mse FROM df"
        ).pl()[0, "mse"]
        metrics.append({"iteration": i + 1, "mse": float(mse)})
    return metrics


def plot_iteration_results(
    data: pl.Series,
    forecasts: list[np.ndarray],
    title: str,
    output_path: Path,
    plot: bool = False,
):
    colors = ["#D4A574", "#8B6F9E", "#A8C5A0", "#E8A87C", "#95B8D1"]
    historical = data.to_numpy()
    if plot:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(historical, label="Historical Data", color="#4A90A4", linewidth=1.2)
        start = len(historical)
        for i, forecast in enumerate(forecasts):
            x = range(start, start + len(forecast))
            ax.plot(
                x,
                forecast,
                label=f"Iteration {i + 1}",
                color=colors[i % len(colors)],
                linewidth=1.2,
                alpha=0.7,
            )

        ax.set_xlabel("Time")
        ax.set_ylabel("Value")
        ax.set_title(title)
        ax.legend(loc="best")
        plt.tight_layout()
        plt.savefig(output_path, dpi=100, bbox_inches="tight")
        plt.close()
