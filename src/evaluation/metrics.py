# Responsable: A y B (compartido: lo usan el backtest de A y la simulación de B)
"""Métricas de evaluación de carteras."""
import pandas as pd


def volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Volatilidad anualizada de una serie de retornos de cartera."""
    raise NotImplementedError


def sharpe(returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = 252) -> float:
    """Ratio de Sharpe anualizado."""
    raise NotImplementedError


def max_drawdown(returns: pd.Series) -> float:
    """Máxima caída desde un máximo (drawdown) de la curva de capital."""
    raise NotImplementedError


def turnover(weights: pd.DataFrame) -> float:
    """Rotación media entre rebalanceos (filas = fechas de rebalanceo, columnas = tickers)."""
    raise NotImplementedError


def effective_n(weights: pd.Series) -> float:
    """Número efectivo de activos: 1 / sum(w_i^2)."""
    raise NotImplementedError
