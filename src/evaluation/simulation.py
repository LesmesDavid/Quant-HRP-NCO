# Responsable: B
"""Simulación Monte Carlo de ruido en la matriz de covarianza.

Mide la estabilidad de los pesos de cada método cuando la covarianza
estimada se perturba con ruido.
"""
import numpy as np
import pandas as pd
from src.methods.nco import opt_port

def true_block_cov(n_blocks, block_size, rho, seed):
    # Validamos rho
    # regla: −1/(block_size−1) < ρ < 1
    if (block_size > 1)  and (not (-1/(block_size - 1) < rho < 1)):
        raise ValueError(f"Invalid value of rho ({rho}). With blocks of {block_size} assets it must be "
                         f"greater than {-1/(block_size - 1):.4f} and smaller than 1.")
    # Creamos la matriz de correlación nxn con los bloques b.
    # Dice cuánto se mueven juntos dos activos, no cuánto se mueve cada uno.

    n = n_blocks*block_size
    M = np.zeros((n, n))
    for b in range(n_blocks):
        d = slice(b*block_size,(b+1)*block_size)
        M[d,d] = rho
    np.fill_diagonal(M, 1)

    # Ahora generamos N volatilidades Uniformes (desviación típica de sus rendimientos: mide cuánto oscila su precio). 
    # La covarianza, que es lo que usa Markowitz, necesita además la escala de cada activo. 
    # Esa escala son las volatilidades. Por eso, en el paso 3, Σ_ij = ρ_ij σ_i σ_j.
    # Para la aleatoriedad, crea un generador con np.random.default_rng(seed) 
    # dentro de la función y saca de él todos los números aleatorios.
    rng = np.random.default_rng(seed)
    vol = rng.uniform(low=0.05, high=0.20, size=n)

    #El paso 3 será pasar de correlación a covarianza. 

    # La correlación de DOS activos se define como su covarianza dividida por el producto de sus volatilidades.
    # Manipulando la fórmula, obtenemos que debemos hacer el producto matricial de D R D, 
    # donde D es la matriz diagonal de volatilidades y R es la matriz que hemos construido antes.
    # Por motivos de eficiencia, vamos a construir una matriz cuyo elemento (i, j) sea 
    # σ_i σ_j y la vamos a multiplicar elemento a elemento por ρ.
    outerprod = np.outer(vol,vol)
    cov = outerprod*M

    # Ahora vamos a crear los retornos esperados μ
    # μ_i es el retorno esperado de un activo i; cuanto espero que rinda de media en un año.
    # Si sacáramos μ de una distribución cualquiera, 
    # podríamos tener, por ejemplo, activos de mucho retorno y muy poca volatilidad, cosa que no existe en la realidad. 
    # La solución es encontrar μ a través del ratio de Sharpe:
    # μ_i = SR_i · σ_i

    shrp = rng.normal(loc=1,scale=1, size = n)
    mu = vol * shrp

    return cov, mu


def monte_carlo(methods, n_trials=100, n_obs=1000, n_blocks=10, block_size=5,
                rho=0.8, world_seed=3, seed=32):
    """Simulación Monte Carlo: compara métodos de cartera de mínima varianza
    cuando la covarianza se estima con ruido.

    Crea un mundo verdadero con clusters (true_block_cov), simula rendimientos
    a partir de él y mide cuánto se equivoca cada método al construir su
    cartera con esos datos ruidosos.

    Parameters
    ----------
    methods : dict
        {nombre: función}. Cada función cumple la firma común del proyecto:
        recibe un DataFrame de rendimientos y devuelve una pd.Series de pesos.
    n_trials : int
        Número de simulaciones.
    n_obs : int
        Observaciones (días) simuladas en cada simulación.
    n_blocks, block_size, rho :
        Estructura del mundo verdadero: número de clusters, activos por
        cluster y correlación dentro de cada cluster.
    world_seed : int
        Semilla del mundo verdadero (siempre el mismo mundo).
    seed : int
        Semilla del ruido (los datos simulados).

    Returns
    -------
    dict
        {nombre: {"rmse": [...], "excess_var": [...]}}, con un valor por
        simulación en cada lista.
        - rmse: distancia entre los pesos del método y los pesos verdaderos.
        - excess_var: varianza verdadera de la cartera del método respecto a
          la mínima posible (0.10 = un 10% más). Nunca negativa.
    """

    # --- PREPARACIÓN (se hace una sola vez) ---

    # Mundo verdadero. true_mu no se usa para los pesos (todo es mínima
    # varianza), pero sí para generar los datos.
    true_cov, true_mu = true_block_cov(n_blocks, block_size, rho, world_seed)

    # Pesos verdaderos: la cartera de mínima varianza con la Σ verdadera.
    # Es la "hoja de soluciones" del examen.
    w_true = opt_port(true_cov)

    # Varianza de la mejor cartera posible: la referencia del exceso.
    var_best = w_true @ true_cov @ w_true

    # Nombres inventados para los activos ("A0", "A1", ...). Los métodos los
    # necesitan porque devuelven Series indexadas por ticker.
    N = true_cov.shape[0]
    tickers = [f"A{i}" for i in range (N)]

    # Un diccionario por método, con una lista vacía por métrica.
    results = {}
    for name in methods:
        results[name] = {"rmse": [], "excess_var": []}

    # Generador del ruido: se crea UNA vez, fuera del bucle,
    # para que cada simulación tenga datos distintos.
    rng = np.random.default_rng(seed)

    # --- SIMULACIONES ---
    for _ in range(n_trials):
        # Rendimientos "observados": (n_obs, N), cada fila un día y cada
        # columna un activo. Vienen del mundo verdadero, pero con ruido.
        data = rng.multivariate_normal(true_mu, true_cov, n_obs)
        returns = pd.DataFrame(data, columns=tickers)

        # Cada método construye su cartera solo con los datos ruidosos:
        # nunca ve true_cov.
        for name, fn in methods.items():
            w = fn(returns).to_numpy()

            # Métrica 1: lo lejos que están sus pesos de los verdaderos.
            err = np.sqrt(np.mean((w - w_true) ** 2))
            results[name]["rmse"].append(err)

            # Métrica 2: el riesgo REAL de su cartera, medido con la Σ
            # verdadera, comparado con el de la mejor cartera posible.
            # Es justa para todos los métodos, persigan o no los pesos
            # de Markowitz.
            alt_var = w @ true_cov @ w
            excess_var = alt_var/var_best - 1
            results[name]["excess_var"].append(excess_var)

    return results

def summarize(results):
    """Resume los resultados de monte_carlo en una tabla.

    Parameters
    ----------
    results : dict
        La salida de monte_carlo: {nombre: {"rmse": [...], "excess_var": [...]}}.

    Returns
    -------
    pd.DataFrame
        Una fila por método y una columna por métrica, con la media de cada
        métrica sobre todas las simulaciones.
    """
    # Un diccionario por método con las medias en vez de las listas.
    rows = {}
    for name, metrics in results.items():
        rows[name] = {
            "rmse": np.mean(metrics["rmse"]),
            "excess_var": np.mean(metrics["excess_var"]),
        }

    # orient="index": las claves de fuera (los métodos) son las filas.
    return pd.DataFrame.from_dict(rows, orient="index")