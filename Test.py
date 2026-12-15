from pathlib import Path
import numpy as np
import pandas as pd
from src.evaluation.simulation import monte_carlo, summarize
from src.methods.benchmarks import (
    equal_weights,
    inverse_variance_weights,
    min_variance_lw_weights,
    min_variance_weights,
)
from src.methods.hrp import hrp_weights


def _load_returns() -> pd.DataFrame:
    base_dir = Path(__file__).resolve().parent
    parquet_path = base_dir / "data" / "returns.parquet"

    if not parquet_path.exists():
        alt_path = base_dir.parent / "data" / "returns.parquet"
        if alt_path.exists():
            parquet_path = alt_path
        else:
            raise FileNotFoundError(
                f"No se encontró returns.parquet en {parquet_path} ni en {alt_path}. "
                "Revisa dónde quedó la carpeta data/."
            )

    returns = pd.read_parquet(parquet_path)
    print("--- 1. Inspección de returns.parquet ---")
    print(f"Ruta usada: {parquet_path}")
    print(f"Dimensiones (filas x activos): {returns.shape}")
    print(f"Rango de fechas: {returns.index.min()} a {returns.index.max()}")
    print(f"Valores nulos totales: {returns.isna().sum().sum()}")
    print(f"Activos incluidos: {list(returns.columns)}\n")
    return returns


def _assert_valid_weights(weights: pd.Series, expected_columns: pd.Index, name: str) -> None:
    assert isinstance(weights, pd.Series), f"{name}: debe devolver una pd.Series"
    assert list(weights.index) == list(expected_columns), f"{name}: el orden de los tickers no coincide"
    assert not weights.isna().any(), f"{name}: hay valores NaN en los pesos finales"
    assert (weights >= 0).all(), f"{name}: existen pesos negativos (debe ser long-only)"
    assert np.isclose(weights.sum(), 1.0), f"{name}: los pesos suman {weights.sum()}, no 1.0"


def verify_hrp_pipeline(returns: pd.DataFrame) -> None:
    weights = hrp_weights(returns)
    _assert_valid_weights(weights, returns.columns, "hrp_weights")

    print("--- 2. Pesos HRP calculados (Top 10 mayor peso) ---")
    print(weights.sort_values(ascending=False).head(10).round(4))
    print(f"\nSuma total de pesos: {weights.sum():.6f}")


def verify_benchmarks(returns: pd.DataFrame) -> None:
    for name, fn in [
        ("equal_weights", equal_weights),
        ("inverse_variance_weights", inverse_variance_weights),
    ]:
        weights = fn(returns)
        _assert_valid_weights(weights, returns.columns, name)

        print(f"\n--- {name} (Top 5) ---")
        print(weights.sort_values(ascending=False).head(5).round(4))


def verify_simulation() -> None:
    methods = {
        "Equal": equal_weights,
        "InvVar": inverse_variance_weights,
        "MinVar": min_variance_weights,
        "MinVar_LW": min_variance_lw_weights,
        "HRP": hrp_weights,
    }

    results = monte_carlo(methods, n_trials=20, n_obs=1000)
    summary_df = summarize(results)

    assert not summary_df.isna().any().any(), "La tabla resumen de simulación contiene NaN"
    print("\n--- 4. Simulación Monte Carlo (resumen) ---")
    print(summary_df.round(4))

from src.evaluation.backtest import run_backtest


def verify_backtest(returns: pd.DataFrame) -> None:
    methods = {
        "Equal": equal_weights,
        "InvVar": inverse_variance_weights,
        "MinVar": min_variance_weights,
        "MinVar_LW": min_variance_lw_weights,
        "HRP": hrp_weights,
    }

    port_rets, weights_hist, summary_df = run_backtest(
        returns,
        methods=methods,
        window=252,
        rebalance_every=21,
    )

    assert not port_rets.isna().any().any(), "Los retornos del backtest contienen NaN"
    assert not summary_df.isna().any().any(), "La tabla resumen del backtest contiene NaN"
    for name, w_df in weights_hist.items():
        assert np.allclose(w_df.sum(axis=1), 1.0), f"{name}: los pesos rebalanceados no suman 1"

    print("\n--- 5. Backtest Rolling Out-of-Sample (2011-2025) ---")
    print(summary_df.round(4))


if __name__ == "__main__":
    returns_df = _load_returns()
    verify_hrp_pipeline(returns_df)
    verify_benchmarks(returns_df)
    verify_simulation()
    verify_backtest(returns_df)
    print("\nTodas las comprobaciones pasaron correctamente.")