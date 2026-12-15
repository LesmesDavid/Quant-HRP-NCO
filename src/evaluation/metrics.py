# Responsable: A y B (compartido: lo usan el backtest de A y la simulación de B)
"""Métricas de evaluación de carteras."""
import numpy as np
import pandas as pd


def volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Volatilidad anualizada de una serie de retornos de cartera.

    Representa cuánto oscilan los rendimientos de la cartera alrededor de su
    media en términos anuales (asumiendo 252 días hábiles por año). Es una
    medida clásica de dispersión o riesgo total: cuanto mayor es, más bruscos
    son los vaivenes diarios del valor de la cartera.
    """
    clean = returns.dropna()
    if len(clean) < 2:
        return np.nan
    return float(clean.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe(returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = 252) -> float:
    """Ratio de Sharpe anualizado.

    Mide el rendimiento anualizado que obtiene la cartera por encima de la tasa
    libre de riesgo (`risk_free`) por cada unidad de volatilidad asumida.
    Sirve para comparar estrategias con distinto nivel de riesgo: un Sharpe más
    alto indica mejor eficiencia riesgo-retorno (por ejemplo, un valor de 1.0
    implica ganar 1 unidad de exceso de retorno por cada 1 de volatilidad).
    """
    clean = returns.dropna()
    vol = volatility(clean, periods_per_year=periods_per_year)
    if np.isnan(vol) or np.isclose(vol, 0.0):
        return np.nan
    ann_return = float(clean.mean() * periods_per_year)
    return float((ann_return - risk_free) / vol)


def max_drawdown(returns: pd.Series) -> float:
    """Máxima caída desde un máximo (drawdown) de la curva de capital.

    Representa el peor porcentaje perdido desde un pico histórico de riqueza
    hasta el valle posterior antes de recuperar ese máximo (devuelto como valor
    negativo o cero, p. ej. -0.30 significa una caída del 30%). Captura el
    dolor o riesgo de pérdida acumulada en rachas bajistas, algo que la
    volatilidad por sí sola no distingue entre subidas y bajadas.
    """
    clean = returns.dropna()
    if clean.empty:
        return np.nan
    wealth = (1.0 + clean).cumprod()
    running_max = wealth.cummax()
    drawdown = (wealth / running_max) - 1.0
    return float(drawdown.min())


def turnover(weights: pd.DataFrame) -> float:
    """Rotación media entre rebalanceos.

    Representa cuánto cambia la composición de la cartera en cada rebalanceo
    respecto a la anterior (filas = fechas de rebalanceo, columnas = tickers).
    Con rotación neta (`sum(|w_t - w_{t-1}|) / 2`), un valor de 0.20 significa
    que en promedio se rota un 20% del capital en cada ajuste; mayor rotación
    implica más costes de transacción e inestabilidad de pesos.
    """
    clean = weights.dropna(how="all")
    if len(clean) < 2:
        return 0.0
    diffs = clean.diff().iloc[1:].abs().sum(axis=1) / 2.0
    return float(diffs.mean())


def effective_n(weights: pd.Series) -> float:
    """Número efectivo de activos: 1 / sum(w_i^2).

    Representa cuántos activos «equivalentes» con peso igualitario están
    soportando realmente el peso de la cartera. Va desde 1.0 (todo concentrado
    en un solo activo) hasta N (todos los activos tienen exactamente el mismo
    peso 1/N); ayuda a detectar si una estrategia concentra demasiado el capital.
    """
    clean = weights.dropna()
    denom = float((clean ** 2).sum())
    if np.isclose(denom, 0.0):
        return np.nan
    return float(1.0 / denom)