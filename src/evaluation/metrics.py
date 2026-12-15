# Responsable: A y B (compartido: lo usan el backtest de A y la simulación de B)
"""Métricas de evaluación de carteras."""
import numpy as np
import pandas as pd


def volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Volatilidad anualizada de una serie de retornos.

    Explica cuánto suelen oscilar los rendimientos de la cartera alrededor de su
    promedio en un año, escalando la dispersión observada según el número de
    periodos por año. Sirve como termómetro de inestabilidad o riesgo total:
    cuanto mayor es, más bruscos son los vaivenes del valor de la cartera.
    """
    clean = returns.dropna()
    if len(clean) < 2:
        return np.nan
    return float(clean.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe(returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = 252) -> float:
    """Ratio de Sharpe anualizado.

    Explica qué rendimiento anual extra obtiene la cartera frente a una
    referencia sin riesgo por cada unidad de volatilidad que asume. La lógica
    es comparar estrategias en igualdad de condiciones de riesgo: un valor más
    alto indica que el retorno compensa mejor los altibajos de la cartera.
    """
    clean = returns.dropna()
    vol = volatility(clean, periods_per_year=periods_per_year)
    if np.isnan(vol) or np.isclose(vol, 0.0):
        return np.nan
    ann_return = float(clean.mean() * periods_per_year)
    return float((ann_return - risk_free) / vol)


def max_drawdown(returns: pd.Series) -> float:
    """Máxima caída desde un máximo (drawdown) sobre retornos simples.

    Explica cuál ha sido el peor bache acumulado desde un pico de riqueza hasta
    el suelo posterior antes de recuperar ese máximo. La lógica consiste en
    reconstruir la evolución de la riqueza con retornos simples, ir siguiendo el
    mejor nivel alcanzado hasta cada momento y medir cuánto se ha caído desde él;
    ayuda a ver el impacto de rachas bajistas prolongadas.
    """
    clean = returns.dropna()
    if clean.empty:
        return np.nan
    wealth = (1.0 + clean).cumprod()
    running_max = wealth.cummax()
    drawdown = (wealth / running_max) - 1.0
    return float(drawdown.min())


def turnover(weights: pd.DataFrame) -> float:
    """Rotación neta media entre filas consecutivas de pesos.

    Explica qué proporción de la cartera hay que comprar y vender en cada ajuste
    para pasar de una composición a la siguiente. La lógica es comparar los pesos
    previos al cambio con los nuevos pesos objetivo y quedarse con la rotación
    neta (evitando contar dos veces una misma operación de compra y venta);
    cuanto mayor es, más costes de transacción y fricción operativa genera.
    """
    clean = weights.dropna(how="all")
    if len(clean) < 2:
        return 0.0
    diffs = clean.diff().iloc[1:].abs().sum(axis=1) / 2.0
    return float(diffs.mean())


def effective_n(weights: pd.Series) -> float:
    """Número efectivo de activos.

    Explica a cuántos activos repartidos a partes iguales equivale el nivel de
    diversificación real de la cartera. La lógica penaliza los pesos grandes
    para reflejar concentración: si pocos activos concentran casi todo el peso,
    el número efectivo cae cerca de uno; si el reparto es equilibrado, se acerca
    al total de activos disponibles.
    """
    clean = weights.dropna()
    denom = float((clean ** 2).sum())
    if np.isclose(denom, 0.0):
        return np.nan
    return float(1.0 / denom)