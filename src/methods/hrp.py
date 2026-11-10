# Responsable: A
"""Hierarchical Risk Parity (López de Prado, 2016)."""
import pandas as pd


def hrp_weights(returns: pd.DataFrame) -> pd.Series:
    """Pesos de Hierarchical Risk Parity.

    Pasos previstos: clustering jerárquico sobre la distancia de correlación,
    cuasi-diagonalización de la covarianza y bisección recursiva.

    Parameters
    ----------
    returns : pd.DataFrame
        Ventana de retornos logarítmicos diarios (filas = fechas, columnas = tickers).

    Returns
    -------
    pd.Series
        Pesos indexados por ticker que suman 1.
    """
    raise NotImplementedError
