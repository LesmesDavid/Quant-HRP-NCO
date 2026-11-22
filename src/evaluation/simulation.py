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


def monte_carlo(methods, n_trials=100, n_obs=1000, n_blocks=10, block_size=5, rho=0.8, world_seed=3, seed=32):
    
    # TROZO A: la respuesta correcta
    # Mundo verdadero (semilla fija: siempre el mismo mundo).
    true_cov, true_mu = true_block_cov(n_blocks, block_size, rho, world_seed)

    w_true = opt_port(true_cov)

    N = true_cov.shape[0]

    tickers = [f"A{i}" for i in range (N)]

    results = {}
    for name in methods:
        results[name] = []


    # Generador del ruido: se crea UNA vez, fuera del bucle,
    # para que cada simulación tenga datos distintos.
    rng = np.random.default_rng(seed)

    for _ in range(n_trials):
        # TROZO B: datos con ruido y estimación
        # (n_obs, N): cada fila es una observación, cada columna un activo.
        data = rng.multivariate_normal(true_mu, true_cov, n_obs)
        returns = pd.DataFrame(data, columns=tickers)

        for name, fn in methods.items():
            w = fn(returns).to_numpy()
            err = np.sqrt(np.mean((w - w_true) ** 2))
            results[name].append(err)


    return results
