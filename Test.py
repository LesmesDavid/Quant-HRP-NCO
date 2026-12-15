import yfinance as yf
import pandas as pd

# Descargamos los datos de 3 acciones de ejemplo (Apple, Microsoft, Google) para el año pasado
tickers = ["AAPL", "MSFT", "GOOGL"]
print("Descargando datos...")

data = yf.download(tickers, start="2025-01-01", end="2026-01-01")['Close']

print("\n¡Datos descargados con éxito! Aquí tienes las primeras filas:")
print(data.head())