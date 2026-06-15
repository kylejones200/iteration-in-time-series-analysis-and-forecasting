# Iteration in Time Series Analysis

This project demonstrates iterative approaches to time series analysis and forecasting.

## Business context

Forecasting doesn't run in a straight line. It loops. It adapts. It adjusts with every new piece of information, every shift in context, every surprise that catches the model off guard. A good forecasting system doesn't just produce a number --- it learns. It listens. It combines the cold edge of data with the messy intuition of experience. This chapter breaks down how time series analysis works when it's done right --- iterative, responsive, and grounded in both models and people.

The flowchart we'll walk through captures that back-and-forth. It doesn't just show a pipeline. It shows a system.

It starts with historical data. Past observations give us the raw material. That could mean transaction logs, economic indicators, or sensor data. Anything that unfolds over time. This data feeds into a model --- maybe something simple like a moving average, or something heavy-duty like a neural net trained across multiple seasons of behavior. Either way, the goal is the same: generate a forecast from what's come before.

## Article

Medium article: [Iteration of Time Series Analysis and Forecasting](https://medium.com/@kylejones_47003/iteratiation-of-time-series-analysis-and-forecasting-a8eb17f37d52)

## Project Structure

```
.
├── README.md           # This file
├── main.py            # Main entry point (pandas + scikit-learn)
├── config.yaml        # Configuration file
├── pyproject.toml     # Python dependencies
├── src/               # Core functions
│   └── core.py        # Iterative analysis and plotting functions
├── polars_duckdb/     # Polars + DuckDB rewrite (no sklearn)
├── tests/             # Unit tests
└── images/            # Generated plots and figures
```

## Configuration

Edit `config.yaml` to customize:
- Data source or synthetic generation
- Number of iterations
- Forecast horizon
- Output settings

## Iterative Methods

Iterative approaches:
- Refine forecasts through multiple iterations
- Incorporate feedback from previous predictions
- Improve accuracy over time

## Caveats

- By default, generates synthetic time series data.
- Iteration strategy depends on the specific problem.
- Convergence criteria should be defined for production use.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).