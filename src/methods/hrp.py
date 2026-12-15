# Responsable: David (A)
"""Hierarchical Risk Parity (López de Prado, 2016)."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def _distance_matrix(corr_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Returns the distance_matrix
    Distance_matrix: It translates correlations in [-1, 1] into distances in [0, 1].

    corr = +1 -> distance = 0 (most similar)
    corr = -1 -> distance = 1 (most distant)
    corr =  0 -> distance = sqrt(1/2)
    """
    distance_matrix = np.sqrt((1-corr_matrix)/2)
    return distance_matrix


def _get_linkage(distance_matrix: pd.DataFrame) -> np.ndarray:
    """
    Returns the linkage_matrix
    Linkage_matrix: It is the matrix that represents the distance and elements of a cluster
    created by linking two clusters(primitives)
    """
    condensed_dist = squareform(distance_matrix.values, checks=False)
    linkage_matrix = linkage(condensed_dist, method="single")
    return linkage_matrix


def _quasi_diagonalize(clustering: np.ndarray, cov_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Return the sorted covariance matrix
    Sorted_cov_matrix: Is the cov_matrix but sorted following the cluster order
    """
    cuasi_diagonalization_list = leaves_list(clustering)
    sorted_index = cov_matrix.columns[cuasi_diagonalization_list]
    sorted_cov_matrix = cov_matrix.loc[sorted_index, sorted_index]
    return sorted_cov_matrix


def _get_cluster_var(sorted_cov_matrix: pd.DataFrame, items: list[str]) -> float:
    """
    Return the variance of a cluster using inverse-variance weights.
    """
    sub_cov = sorted_cov_matrix.loc[items, items]
    ivp = 1.0 / np.diag(sub_cov)
    weights = ivp / ivp.sum()
    return float(weights.T @ sub_cov.values @ weights)


def _recursive_bisection(sorted_cov_matrix: pd.DataFrame, items: list[str] | None = None) -> pd.Series:
    """
    Through recursive bisection, it returns the weight associated to every item
    we are using
    """
    if items is None:
        items = list(sorted_cov_matrix.columns)

    weights = pd.Series(1.0, index=sorted_cov_matrix.columns, dtype=float)

    def _bisect(sub_items: list[str]) -> None:
        if len(sub_items) <= 1:
            return

        mid = len(sub_items) // 2
        left_items = sub_items[:mid]
        right_items = sub_items[mid:]

        var_left = _get_cluster_var(sorted_cov_matrix, left_items)
        var_right = _get_cluster_var(sorted_cov_matrix, right_items)
        alpha = 1.0 - (var_left / (var_left + var_right))

        weights.loc[left_items] *= alpha
        weights.loc[right_items] *= (1.0 - alpha)

        _bisect(left_items)
        _bisect(right_items)

    _bisect(items)
    return weights


def hrp_weights(returns: pd.DataFrame) -> pd.Series:
    """
    Compute Hierarchical Risk Parity weights from a returns DataFrame.

    Pesos de Hierarchical Risk Parity.
    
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

    clean_returns = returns.dropna()
    cov_matrix = clean_returns.cov() * 252
    corr_matrix = clean_returns.corr()

    dist_matrix = _distance_matrix(corr_matrix)
    clustering = _get_linkage(dist_matrix)
    sorted_cov = _quasi_diagonalize(clustering, cov_matrix)
    weights = _recursive_bisection(sorted_cov)

    return weights.reindex(returns.columns)

