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
    usando solo los últimos días disponibles en retornos logarítmicos (ventana móvil),
    convierte los retornos diarios out-of-sample a simples (`np.expm1`) para la
    agregación, deriva de pesos y curva/drawdown, y mide el turnover en cada
    rebalanceo real (`idx > 0`) contra los pesos derivados anteriores (sin incluir
    el cero inicial ni normalizar silenciosamente pesos que no sumen 1).

    Parameters
    ----------
    returns : pd.DataFrame
        Rendimientos logarítmicos diarios de los activos (filas = fechas, columnas = tickers).
    methods : dict
        Diccionario `{nombre: funcion}` donde cada función recibe un DataFrame de
        rendimientos históricos en log-returns y devuelve una `pd.Series` con los
        pesos de la cartera (que deben sumar 1).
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
        Rendimientos simples diarios fuera de muestra de cada estrategia.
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

    # Retornos simples diarios solo para agregación OOS, deriva y drawdown
    simple_returns_all = np.expm1(clean_returns.to_numpy(dtype=float))

    oos_dates = clean_returns.index[window:]
    portfolio_returns = pd.DataFrame(
        index=oos_dates, columns=list(methods.keys()), dtype=float
    )
    weights_history: Dict[str, pd.DataFrame] = {}
    realized_turnovers: Dict[str, list] = {}

    for name, fn in methods.items():
        current_w = np.zeros(n_assets, dtype=float)
        rebal_records = []
        rebal_dates = []
        daily_rets = []
        rebal_turnovers = []

        for idx, t in enumerate(range(window, n_days)):
            day_simple_vec = simple_returns_all[t]

            # Rebalanceo al inicio del periodo out-of-sample y cada `rebalance_every` días
            if idx % rebalance_every == 0:
                train_slice = clean_returns.iloc[t - window : t]  # log-returns
                w_series = fn(train_slice).reindex(clean_returns.columns)

                if w_series.isna().any():
                    raise ValueError(
                        f"{name}: devolvió NaN en los pesos para la fecha {clean_returns.index[t]}"
                    )

                new_w = w_series.to_numpy(dtype=float)
                if not np.isclose(np.sum(new_w), 1.0, atol=1e-6):
                    raise ValueError(
                        f"{name}: los pesos no suman 1 (suma={np.sum(new_w):.6f}) "
                        f"en la fecha {clean_returns.index[t]}"
                    )

                # Turnover contra la cartera derivada al cierre del día anterior (excluyendo idx == 0)
                if idx > 0:
                    rebal_turnovers.append(float(0.5 * np.sum(np.abs(new_w - current_w))))

                current_w = new_w
                rebal_records.append(current_w.copy())
                rebal_dates.append(clean_returns.index[t])

            # Retorno simple de la cartera en el día t
            port_ret = float(np.dot(current_w, day_simple_vec))
            daily_rets.append(port_ret)

            # Deriva diaria de pesos entre rebalanceos con retornos simples
            denom = 1.0 + port_ret
            if not np.isclose(denom, 0.0):
                current_w = current_w * (1.0 + day_simple_vec) / denom

        portfolio_returns[name] = daily_rets
        weights_history[name] = pd.DataFrame(
            rebal_records, index=rebal_dates, columns=clean_returns.columns
        )
        realized_turnovers[name] = rebal_turnovers

    summary_rows = {}
    for name in methods:
        r = portfolio_returns[name]
        w_df = weights_history[name]
        ann_ret = float(r.mean() * periods_per_year)
        avg_eff_n = float(w_df.apply(effective_n, axis=1).mean())
        avg_turnover = (
            float(np.mean(realized_turnovers[name]))
            if len(realized_turnovers[name]) > 0
            else 0.0
        )

        summary_rows[name] = {
            "ann_return": ann_ret,
            "volatility": volatility(r, periods_per_year=periods_per_year),
            "sharpe": sharpe(r, periods_per_year=periods_per_year),
            "max_drawdown": max_drawdown(r),
            "turnover": avg_turnover,
            "effective_n": avg_eff_n,
        }

    summary = pd.DataFrame.from_dict(summary_rows, orient="index")
    return portfolio_returns, weights_history, summary