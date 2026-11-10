"""Métodos de asignación de cartera.

Todos cumplen la misma firma:
    def weights(returns: pd.DataFrame) -> pd.Series
Reciben una ventana de retornos (filas = fechas, columnas = tickers) y devuelven
pesos indexados por ticker que suman 1.
"""
