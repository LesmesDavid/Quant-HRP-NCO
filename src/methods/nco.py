# Responsable: B
"""Nested Clustered Optimization (López de Prado, 2019)."""
import pandas as pd


def nco_weights(returns: pd.DataFrame) -> pd.Series:
    """Pesos de Nested Clustered Optimization.

    Pasos previstos: clustering de la matriz de correlación, optimización
    intra-cluster, reducción de la covarianza a nivel de cluster y
    optimización inter-cluster.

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
