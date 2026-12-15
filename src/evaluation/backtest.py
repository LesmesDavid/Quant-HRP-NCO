# Responsable: A
"""Backtest rolling (out-of-sample) de los métodos de src/methods/.

Cada método se llama con la firma común weights(returns) -> pd.Series
sobre ventanas móviles de data/returns.parquet.
"""

# Responsable: A
"""Backtest rolling (out-of-sample) de los métodos de src/methods/.

Cada método se llama con la firma común weights(returns) -> pd.Series
sobre ventanas móviles de data/returns.parquet.
"""
from typing import Callable, Dict, Tuple
import numpy as np
import pandas as pd
from src.evaluation.metrics import (
    effective_n,
    max_drawdown,
    sharpe,
    turnover,
    volatility,
)


def run_backtest(
    returns: pd.DataFrame,
    methods: Dict[str, Callable[[pd.DataFrame], pd.Series]],
    window: int = 252,
    rebalance_every: int = 21,
    periods_per_year: int = 252,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Ejecuta un backtest rolling fuera de muestra (out-of-sample) para comparar métodos.

   Simula cómo habría rendido cada cartera en el pasado sin mirar al futuro.

    Idea general: cada cierto tiempo (por ejemplo, cada mes) calcula los pesos
    usando solo los últimos días disponibles (ventana móvil), aplica esos pesos
    día a día dejando que se muevan con el mercado hasta el siguiente ajuste y,
    al final, resume rentabilidad, riesgo y rotación de cada método.

    Parameters
    ----------
    returns : pd.DataFrame
        Rendimientos diarios de los activos (filas = fechas, columnas = tickers).
    methods : dict
        Diccionario `{nombre: funcion}` donde cada función recibe un DataFrame de
        rendimientos históricos y devuelve una `pd.Series` con los pesos de la cartera.
    window : int, default 252
        Tamaño de la ventana móvil de estimación en días hábiles (252 ≈ 1 año).
    rebalance_every : int, default 21
        Cada cuántos días hábiles se recalculan y aplican los pesos objetivo
        (21 ≈ mensual, 63 ≈ trimestral).
    periods_per_year : int, default 252
        Número de periodos (días hábiles) por año usado para anualizar métricas.

    Returns
    -------
    portfolio_returns : pd.DataFrame
        Rendimientos diarios fuera de muestra de cada estrategia.
    weights_history : dict[str, pd.DataFrame]
        Pesos asignados en cada fecha de rebalanceo por estrategia.
    summary : pd.DataFrame
        Tabla comparativa final con las métricas clave de cada método.
    """
    clean_returns = returns.dropna()
    n_days, n_assets = clean_returns.shape

    if n_days <= window:
        raise ValueError(
            f"No hay suficientes observaciones ({n_days}) para una ventana de {window} días."
        )

    oos_dates = clean_returns.index[window:]
    portfolio_returns = pd.DataFrame(
        index=oos_dates, columns=list(methods.keys()), dtype=float
    )
    weights_history: Dict[str, pd.DataFrame] = {}

    for name, fn in methods.items():
        current_w = np.zeros(n_assets, dtype=float)
        rebal_records = []
        rebal_dates = []
        daily_rets = []

        for idx, t in enumerate(range(window, n_days)):
            # Rebalanceo al inicio del periodo out-of-sample y cada `rebalance_every` días
            if idx % rebalance_every == 0:
                train_slice = clean_returns.iloc[t - window : t]
                w_series = fn(train_slice).reindex(clean_returns.columns)

                if w_series.isna().any():
                    raise ValueError(
                        f"{name}: devolvió NaN en los pesos para la fecha {clean_returns.index[t]}"
                    )

                current_w = w_series.to_numpy(dtype=float)
                rebal_records.append(current_w.copy())
                rebal_dates.append(clean_returns.index[t])

            day_ret_vec = clean_returns.iloc[t].to_numpy(dtype=float)
            port_ret = float(np.dot(current_w, day_ret_vec))
            daily_rets.append(port_ret)

            # Deriva diaria de pesos entre rebalanceos (buy-and-hold)
            denom = 1.0 + port_ret
            if not np.isclose(denom, 0.0):
                current_w = current_w * (1.0 + day_ret_vec) / denom

        portfolio_returns[name] = daily_rets
        weights_history[name] = pd.DataFrame(
            rebal_records, index=rebal_dates, columns=clean_returns.columns
        )

    summary_rows = {}
    for name in methods:
        r = portfolio_returns[name]
        w_df = weights_history[name]
        ann_ret = float(r.mean() * periods_per_year)
        avg_eff_n = float(w_df.apply(effective_n, axis=1).mean())

        summary_rows[name] = {
            "ann_return": ann_ret,
            "volatility": volatility(r, periods_per_year=periods_per_year),
            "sharpe": sharpe(r, periods_per_year=periods_per_year),
            "max_drawdown": max_drawdown(r),
            "turnover": turnover(w_df),
            "effective_n": avg_eff_n,
        }

    summary = pd.DataFrame.from_dict(summary_rows, orient="index")
    return portfolio_returns, weights_history, summary