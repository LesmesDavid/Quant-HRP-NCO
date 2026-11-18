# Responsable: B
"""Nested Clustered Optimization (López de Prado, 2019)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples


def cov_to_corr(cov):
    # Este es el paso 3 de la función anterior al revés, de covarianza a correlación. 
    # Es necesario pq NCO hace clustering sobre correlación.
    vol = np.sqrt(np.diag(cov))
    a = cov / np.outer(vol,vol)
    #Recortamos al intervalo [−1, 1]
    corr = np.clip(a, -1, 1)

    return corr


def opt_port(cov, mu=None):
    # Markowitz en forma cerrada: coge la covarianza de unos activos y devuelve cuánto dinero
    # poner en cada uno (los pesos w, que suman 1).
    # Sin mu -> mínima varianza (w ∝ Σ⁻¹1). Con mu -> máximo Sharpe (w ∝ Σ⁻¹μ).
    if mu is None:
        N = cov.shape[0]
        unos = np.ones(N)
        x = np.linalg.solve(cov, unos)
        w = x/(np.sum(x))
    else: 
        x = np.linalg.solve(cov, mu)
        w = x/(np.sum(x))

    return w

def cluster_corr(corr, max_k=10):
    N = corr.shape[0]
    # Básicamente, esta función coge la matriz de correlación y devuelve grupos de activos que se parecen: Los clusters
    # Calculamos la distancia 
    d = np.sqrt((1-corr)/2)
    # Ahora usaremos Kmeans para crear los clusters
    bestq = -np.inf
    best_labels = None
    for k in range(2, min(max_k+1, N)):
        labels = KMeans(n_clusters=k, random_state=0, n_init=10).fit(d).labels_
        s = silhouette_samples(d, labels)
        #q = media(s) / desviación típica(s).
        q = np.mean(s) / np.std(s)
        if q > bestq:
            bestq =q
            best_labels = labels
    clusters = []
    for i in np.unique(best_labels):
        idx = np.where(best_labels==i)[0]
        clusters.append(idx)

    return clusters


def nco(cov, mu=None, max_k=10):
    """
    Nested Clustered Optimization (López de Prado).
    Recibe la covarianza (N x N) y, opcionalmente, los retornos esperados (N).
    Sin mu -> mínima varianza. Con mu -> máximo Sharpe.
    Devuelve los pesos de los N activos.
    """

    # TROZO A: clusters
    # Agrupamos con la correlación (solo estructura: quién se mueve con quién),
    # porque la covarianza mezcla estructura y escala.
    corr = cov_to_corr(cov)
    # Lista de arrays con las posiciones de cada cluster.
    # Ejemplo: [array([0, 1, 4]), array([2, 3])]
    clusters = cluster_corr(corr, max_k)

    # TROZO B: una mini-cartera dentro de cada cluster
    N = cov.shape[0]          # número de activos
    K = len(clusters)         # número de clusters
    # W guarda las mini-carteras: cada COLUMNA es una mini-cartera.
    # Empieza a ceros porque cada activo solo tendrá peso en la columna de su cluster.
    W = np.zeros((N, K))

    # enumerate da parejas (número de cluster, posiciones de sus activos).
    # Ejemplo: (0, [0, 1, 4]), luego (1, [2, 3])
    for j, idx in enumerate(clusters):
        # Submatriz con las filas Y columnas de los activos del cluster.
        # Para optimizar usamos la COVARIANZA, no la correlación:
        # opt_port necesita saber cuánto oscila cada activo.
        subcov = cov[np.ix_(idx, idx)]

        # Trozo de mu de estos activos (si estamos en modo máximo Sharpe).
        if mu is None:
            submu = None
        else:
            submu = mu[idx]

        # Markowitz solo dentro del cluster: cómo repartir el dinero
        # entre sus activos, ignorando el resto. Los pesos suman 1.
        weights = opt_port(subcov, submu)

        # Escribimos esos pesos en la columna j, en las filas de sus activos.
        # El resto de la columna j se queda a 0.
        W[idx, j] = weights



    # TROZO C: optimizar entre clusters
    # Cada mini-cartera (cada columna de W) pasa a ser un "activo sintético",
    # como un fondo. Ahora repartimos el dinero entre K fondos en vez de N activos.

    # Covarianza entre mini-carteras: (K x N) @ (N x N) @ (N x K) = K x K.
    # Diagonal: varianza de cada mini-cartera.
    # Fuera de la diagonal: covarianza entre mini-carteras.
    # Usa la cov ENTERA, así que aquí vuelven a entrar las covarianzas entre
    # clusters que ignoramos al recortar submatrices en el trozo B.
    cov_red = W.T @ cov @ W

    # Retorno esperado de cada mini-cartera: media ponderada de los retornos
    # de sus activos, con los pesos de su columna. (K x N) @ (N) = vector de K.
    # Solo en modo máximo Sharpe; en mínima varianza no se usa.
    if mu is None:
        mu_red = None
    else:
        mu_red = W.T @ mu

    # Markowitz sobre el problema reducido: cuánto dinero va a cada mini-cartera.
    # La matriz es pequeña (K x K) y está bien condicionada, porque los clusters
    # se parecen poco entre sí. Los K pesos suman 1.
    w_inter = opt_port(cov_red, mu_red)


    # TROZO D: combinar y devolver
    # Peso final de cada activo = su peso dentro de su cluster (fila de W)
    #                            × el peso de su cluster (w_inter).
    # (N x K) @ (K) = vector de N pesos, uno por activo.
    # Como cada fila de W tiene un solo número distinto de 0, el producto
    # de cada fila se reduce a: peso_intra × peso_de_su_cluster.
    # Ejemplo: 40% de su mini-cartera × 15% del dinero total = 6%.
    # No hace falta normalizar: cada columna de W suma 1 y w_inter suma 1,
    # así que los pesos finales también suman 1.

    w = W @ w_inter

    return w


def nco_weights(returns: pd.DataFrame, max_k: int = 10) -> pd.Series:
    """Pesos de Nested Clustered Optimization (mínima varianza).

    Adaptador a la firma común del proyecto: calcula la covarianza muestral
    de los retornos y llama a nco().

    Parameters
    ----------
    returns : pd.DataFrame
        Ventana de retornos logarítmicos diarios (filas = fechas, columnas = tickers).
    max_k : int
        Número máximo de clusters que prueba cluster_corr.

    Returns
    -------
    pd.Series
        Pesos indexados por ticker que suman 1.
    """
    # Covarianza muestral (sin anualizar: multiplicar Σ por una constante
    # no cambia los pesos, porque se normalizan para que sumen 1).
    cov = returns.cov().to_numpy()
    w = nco(cov, max_k=max_k)
    return pd.Series(w, index=returns.columns)
