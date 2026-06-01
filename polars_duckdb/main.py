#!/usr/bin/env python3
"""Iterative forecasting — Polars + DuckDB rewrite (no sklearn)."""

import argparse
import logging
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from core import calculate_iteration_metrics, iterative_forecast, plot_iteration_results

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def load_config(config_path: Path | None = None) -> dict:
    if config_path is None:
        config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Iterative forecasting — Polars + DuckDB"
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(config["output"]["figures_dir"])
    )
    output_dir.mkdir(exist_ok=True)
    if args.data_path and args.data_path.exists():
        df = pl.read_csv(args.data_path)
        data = df[:, 0].cast(pl.Float64).rename("value")
    elif config["data"]["generate_synthetic"]:
        rng = np.random.default_rng(config["data"]["seed"])
        n = config["data"]["n_periods"]
        values = np.sin(np.arange(n) / 10) + rng.normal(0, 0.1, n)
        data = pl.Series("value", values.tolist())
    else:
        raise ValueError("No data source specified")

    forecasts = iterative_forecast(
        data,
        n_iterations=config["model"]["n_iterations"],
        horizon=config["model"]["horizon"],
    )
    metrics = calculate_iteration_metrics(forecasts, data.to_numpy())
    for m in metrics:
        logging.info(f"Iteration {m['iteration']}: MSE = {m['mse']:.4f}")

    plot_iteration_results(
        data,
        forecasts,
        "Iterative Time Series Forecasting",
        output_dir / "iteration_results.png",
    )
    logging.info(f"Analysis complete. Figures saved to {output_dir}")


if __name__ == "__main__":
    main()
