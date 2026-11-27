# Hierarchical Risk Parity vs NCO

## Objetivo

Implementar y comparar dos métodos de asignación de cartera basados en clustering:

- **HRP** – Hierarchical Risk Parity (López de Prado, 2016)
- **NCO** – Nested Clustered Optimization (López de Prado, 2019)

frente a cuatro carteras de referencia:

- Equal weight (1/N)
- Inverse-variance
- Markowitz de mínima varianza con covarianza muestral
- Markowitz de mínima varianza con covarianza Ledoit-Wolf

La comparación se hace con dos experimentos:

1. **Backtest rolling** out-of-sample sobre 30 acciones de EE. UU. (6 sectores, 2010–2025): volatilidad, Sharpe, máximo drawdown, turnover y número efectivo de activos (`1/sum(w^2)`).
2. **Simulación Monte Carlo** de ruido en la matriz de covarianza, para medir la estabilidad de los pesos de cada método.

Además, se comparan los clusters obtenidos con los sectores reales (`data/sectors.csv`) mediante el *adjusted Rand index*.

## Reparto de tareas

| Persona | Quién | Tareas | Archivos |
|---|---|---|---|
| A | David (`LesmesDavid`) | HRP, equal weight, inverse-variance, backtest rolling | `src/methods/hrp.py`, `equal_weights` e `inverse_variance_weights` en `src/methods/benchmarks.py`, `src/evaluation/backtest.py` |
| B | Pol (`PolGuichon`) | NCO, Markowitz (muestral y Ledoit-Wolf), simulación Monte Carlo | `src/methods/nco.py`, `min_variance_weights` y `min_variance_lw_weights` en `src/methods/benchmarks.py`, `src/evaluation/simulation.py` |

`src/evaluation/metrics.py` y `src/data.py` son compartidos. Cada archivo indica su responsable en la primera línea (`# Responsable: A` / `# Responsable: B`).

### Firma común de los métodos

Todos los métodos de `src/methods/` deben cumplir:

```python
def weights(returns: pd.DataFrame) -> pd.Series:
    ...
```

Reciben una ventana de retornos (filas = fechas, columnas = tickers) y devuelven pesos **indexados por ticker que suman 1**.

## Estructura

```
hrp-vs-nco/
├── data/                 returns.parquet y sectors.csv (congelados)
├── src/
│   ├── data.py           descarga y preparación de los datos
│   ├── methods/          hrp.py, nco.py, benchmarks.py
│   └── evaluation/       backtest.py, simulation.py, metrics.py
├── notebooks/            exploración y gráficos (cada uno los suyos)
├── results/              figuras y tablas finales
├── requirements.txt
└── README.md
```

## Entorno

Requiere Python 3.10 o superior. Desde la raíz del repo:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Datos

Los retornos ya están en el repo, no hace falta descargar nada:

```python
import pandas as pd

returns = pd.read_parquet("data/returns.parquet")   # retornos log diarios, 30 tickers
sectors = pd.read_csv("data/sectors.csv")           # columnas: ticker, sector
```

- Fuente: Yahoo Finance vía `yfinance`, precios ajustados (`auto_adjust=True`), 2010-01-01 a 2025-12-31.
- Retornos logarítmicos diarios; se eliminan las filas con algún NaN.
- 30 tickers en 6 sectores: Tecnología (AAPL, MSFT, NVDA, GOOGL, ORCL), Finanzas (JPM, BAC, GS, MS, WFC), Energía (XOM, CVX, COP, SLB, EOG), Salud (JNJ, PFE, MRK, UNH, ABT), Consumo básico (PG, KO, PEP, WMT, COST) y Utilities (NEE, DUK, SO, D, AEP).
- Se generaron con `python src/data.py`. El script no sobrescribe los datos si ya existen (hace falta `--force`).

Para importar el código desde un notebook en `notebooks/`:

```python
import sys; sys.path.append("..")
from src.methods.hrp import hrp_weights
```

## Normas de trabajo

- **Nunca trabajar directamente sobre `main`.** Cada uno usa su propia rama (p. ej. `pol/nco`, `david/hrp`) y abre Pull Requests que revisa el otro antes de hacer merge.
- **La lógica va en `src/`.** Los notebooks solo sirven para explorar y hacer gráficos, y cada uno usa los suyos (p. ej. `notebooks/pol_*.ipynb`, `notebooks/david_*.ipynb`).
- **Los datos están congelados** en `data/returns.parquet`; no se vuelven a descargar sin acordarlo.

Flujo típico:

```bash
git checkout main && git pull
git checkout -b pol/nco
# ... trabajar, commits ...
git push -u origin pol/nco          # y abrir el Pull Request en GitHub
```
# Datathon-UPC-2026
