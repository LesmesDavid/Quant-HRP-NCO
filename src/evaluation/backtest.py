# Responsable: A
"""Backtest rolling (out-of-sample) de los métodos de src/methods/.

Cada método se llama con la firma común weights(returns) -> pd.Series
sobre ventanas móviles de data/returns.parquet.
"""
