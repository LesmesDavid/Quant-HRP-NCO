# Responsable: A y B (compartido). Los datos están congelados: no relanzar sin acordarlo.
"""Descarga y prepara los datos del proyecto.

Genera:
    data/returns.parquet  retornos logarítmicos diarios (filas = fechas, columnas = tickers)
    data/sectors.csv      columnas ticker, sector (para el adjusted Rand index)

Uso (desde la raíz del repo):
    python src/data.py            # no sobrescribe si data/returns.parquet ya existe
    python src/data.py --force    # vuelve a descargar (solo si lo habéis acordado)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RETURNS_PATH = DATA_DIR / "returns.parquet"
SECTORS_PATH = DATA_DIR / "sectors.csv"

START = "2010-01-01"
END = "2025-12-31"  # inclusive; yfinance trata `end` como exclusivo, ver download_prices()

SECTORS: dict[str, list[str]] = {
    "Tecnología": ["AAPL", "MSFT", "NVDA", "GOOGL", "ORCL"],
    "Finanzas": ["JPM", "BAC", "GS", "MS", "WFC"],
    "Energía": ["XOM", "CVX", "COP", "SLB", "EOG"],
    "Salud": ["JNJ", "PFE", "MRK", "UNH", "ABT"],
    "Consumo básico": ["PG", "KO", "PEP", "WMT", "COST"],
    "Utilities": ["NEE", "DUK", "SO", "D", "AEP"],
}
TICKERS: list[str] = [t for tickers in SECTORS.values() for t in tickers]

MISSING_WARN = 0.05  # avisar si un ticker tiene más de un 5 % de precios faltantes


def download_prices(tickers: list[str] = TICKERS, start: str = START, end: str = END) -> pd.DataFrame:
    """Precios de cierre ajustados (auto_adjust=True), columnas en el orden de `tickers`."""
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(
        tickers,
        start=start,
        end=end_exclusive,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError("yfinance no ha devuelto datos (¿sin conexión o Yahoo bloqueado?).")
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].set_axis(tickers, axis=1)
    prices = prices.reindex(columns=tickers)
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "date"
    prices.columns.name = None
    return prices.sort_index()


def quality_report(prices: pd.DataFrame) -> tuple[list[str], pd.Series]:
    """Devuelve (tickers fallidos, fracción de precios faltantes por ticker)."""
    missing = prices.isna().mean().sort_values(ascending=False)
    failed = [t for t in prices.columns if prices[t].isna().all()]
    return failed, missing


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Retornos logarítmicos diarios, eliminando cualquier fila con NaN."""
    return np.log(prices).diff().dropna(how="any")


def sectors_table() -> pd.DataFrame:
    return pd.DataFrame(
        [(t, s) for s, tickers in SECTORS.items() for t in tickers], columns=["ticker", "sector"]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="sobrescribe data/returns.parquet")
    args = parser.parse_args(argv)

    if RETURNS_PATH.exists() and not args.force:
        print(f"{RETURNS_PATH.relative_to(ROOT)} ya existe: los datos están congelados. "
              "Usa --force solo si lo habéis acordado.")
        return 0

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    prices = download_prices()

    failed, missing = quality_report(prices)
    print("=== Calidad de la descarga ===")
    print(f"Precios: {prices.shape[0]} filas x {prices.shape[1]} columnas "
          f"({prices.index.min().date()} -> {prices.index.max().date()})")
    print(f"Tickers fallidos: {failed if failed else 'ninguno'}")
    high = missing[missing > MISSING_WARN]
    if high.empty:
        print(f"Ningún ticker supera un {MISSING_WARN:.0%} de precios faltantes "
              f"(máximo: {missing.index[0]} {missing.iloc[0]:.2%}).")
    else:
        print(f"Tickers con más de un {MISSING_WARN:.0%} de faltantes:")
        print(high.map("{:.2%}".format).to_string())

    if failed:
        print(f"ERROR: fallaron {failed}; no se guarda nada.", file=sys.stderr)
        return 1

    returns = log_returns(prices)
    returns.to_parquet(RETURNS_PATH)
    sectors_table().to_csv(SECTORS_PATH, index=False)

    dropped = prices.shape[0] - 1 - returns.shape[0]
    print("\n=== data/returns.parquet ===")
    print(f"{returns.shape[0]} filas x {returns.shape[1]} columnas")
    print(f"Rango de fechas: {returns.index.min().date()} -> {returns.index.max().date()}")
    print(f"Filas eliminadas por NaN (además de la primera): {dropped}")
    print(f"Tamaño: {RETURNS_PATH.stat().st_size / 1024:.0f} KB")
    print(f"Guardado también {SECTORS_PATH.relative_to(ROOT)} ({len(TICKERS)} tickers, {len(SECTORS)} sectores)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
