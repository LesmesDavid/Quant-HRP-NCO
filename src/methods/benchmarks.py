# Responsable: A (equal_weights, inverse_variance_weights) y B (min_variance_weights, min_variance_lw_weights)
"""Carteras de referencia con las que se comparan HRP y NCO."""
import pandas as pd
from src.methods.nco import opt_port
from sklearn.covariance import LedoitWolf


# Responsable: A
def equal_weights(returns: pd.DataFrame) -> pd.Series:
    """Cartera equiponderada: w_i = 1/N.

    Parameters
    ----------
    returns : pd.DataFrame
        Ventana de retornos (filas = fechas, columnas = tickers).

    Returns
    -------
    pd.Series
        Pesos indexados por ticker que suman 1.
    """
    raise NotImplementedError


# Responsable: A
def inverse_variance_weights(returns: pd.DataFrame) -> pd.Series:
    """Cartera de varianza inversa: w_i proporcional a 1/sigma_i^2.

    Parameters
    ----------
    returns : pd.DataFrame
        Ventana de retornos (filas = fechas, columnas = tickers).

    Returns
    -------
    pd.Series
        Pesos indexados por ticker que suman 1.
    """
    raise NotImplementedError


# Responsable: B
def min_variance_weights(returns: pd.DataFrame) -> pd.Series:
    """Markowitz de mínima varianza con la covarianza muestral.

    Parameters
    ----------
    returns : pd.DataFrame
        Ventana de retornos (filas = fechas, columnas = tickers).

    Returns
    -------
    pd.Series
        Pesos indexados por ticker que suman 1.
    """
    cov = returns.cov()
    cov = cov.to_numpy()
    w = opt_port(cov)
    index = returns.columns
    weights = pd.Series(w,index=index)

    return weights


# Responsable: B
def min_variance_lw_weights(returns: pd.DataFrame) -> pd.Series:
    """Markowitz de mínima varianza con covarianza Ledoit-Wolf (shrinkage).

    Parameters
    ----------
    returns : pd.DataFrame
        Ventana de retornos (filas = fechas, columnas = tickers).

    Returns
    -------
    pd.Series
        Pesos indexados por ticker que suman 1.
    """

    cov_lw = LedoitWolf().fit(returns).covariance_
    w = opt_port(cov_lw)
    index = returns.columns
    weights = pd.Series(w,index=index)
    return weights