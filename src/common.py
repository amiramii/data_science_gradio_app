"""Shared paths and row-wise cleaning (safe before a train/test split)."""
from pathlib import Path
import ast, numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
RAW, CLEAN = ROOT/'data/raw', ROOT/'data/processed'
METRICS = ROOT/'artifacts/metrics'

def as_list(v):
    """Turn the text "['Judo']" into a real list."""
    if pd.isna(v): return []
    try: out = ast.literal_eval(v)
    except (ValueError, SyntaxError): return [x.strip(" '") for x in str(v).strip('[]').split(',')]
    return out if isinstance(out, list) else [v]

def basic_clean(df):
    """Trim text, turn empty strings into NaN, drop exact duplicate rows."""
    df = df.copy()
    for c in df.select_dtypes(include=['object','string']):
        df[c] = df[c].str.strip().replace('', np.nan)
    return df.drop_duplicates()

def age_at_games(dates):
    d = pd.to_datetime(dates, errors='coerce')
    later = (d.dt.month > 7) | ((d.dt.month == 7) & (d.dt.day > 26))
    return 2024 - d.dt.year - later.astype(int)
