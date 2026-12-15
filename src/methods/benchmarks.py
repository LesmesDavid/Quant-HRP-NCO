# Responsable: A (equal_weights, inverse_variance_weights) y B (min_variance_weights, min_variance_lw_weights)
"""Carteras de referencia con las que se comparan HRP y NCO."""
import pandas as pd
from src.methods.nco import opt_port
from sklearn.covariance import LedoitWolf


# Responsable: A
def equal_weights(returns: pd.DataFrame) -> pd.Series:
    """
    
    Mismo valor a todos los activos

    Cartera equiponderada: w_i = 1/N.


    Parameters
    ----------
    returns : pd.DataFrame
        Ventana de retornos (filas = fechas, columnas = tickers).

    Returns
    -------
    pd.Series
        Pesos indexados por ticker que suman 1.
    """
    n_assets = len(returns.columns)
    if n_assets == 0:
        return pd.Series(dtype=float)
    return pd.Series(1.0 / n_assets, index=returns.columns, dtype=float)

# Responsable: A
def inverse_variance_weights(returns: pd.DataFrame) -> pd.Series:
    """
    
    Asigna más valor a los menos volatiles y menos a los más volatiles.
    No tiene en cuenta la relación entre activos

    Cartera de varianza inversa: w_i proporcional a 1/sigma_i^2.

    Parameters
    ----------
    returns : pd.DataFrame
        Ventana de retornos (filas = fechas, columnas = tickers).

    Returns
    -------
    pd.Series
        Pesos indexados por ticker que suman 1.
    """
    clean_returns = returns.dropna()
    variances = clean_returns.var() * 252
    inv_var = 1.0 / variances.replace(0.0, pd.NA)
    weights = inv_var / inv_var.sum()
    return weights.reindex(returns.columns).astype(float)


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