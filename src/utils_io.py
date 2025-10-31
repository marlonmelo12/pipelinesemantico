import pandas as pd
import os
from typing import Iterator
from . import config

def read_jsonl_in_chunks(path: str, chunk_size: int = 10000) -> Iterator[pd.DataFrame]:
    """
    Lê um arquivo em .jsonl (um JSON por linha) em pedaços.
    Retorna um generator de DataFrames menores.
    """
    for chunk in pd.read_json(path, lines=True, chunksize=chunk_size):
        yield chunk
        
def write_parquet_append(df: pd.DataFrame, output_path: str):
    """
    Salva um DataFrame em Parquet. Se já existe, fazemos append concatenando em disco.
    """
    if not os.path.exists(output_path):
        df.to_parquet(output_path, index=False)
    else:
        existing = pd.read_parquet(output_path)
        combined = pd.concat([existing, df], ignore_index=True)
        combined.to_parquet(output_path, index=False)
    
    
def ensure_dirs():
    """
    Garante que bronze, silver e gold existam.
    """
    
    os.makedirs(config.BRONZE_DIR, exist_ok=True)
    os.makedirs(config.SILVER_DIR, exist_ok=True)
    os.makedirs(config.GOLD_DIR, exist_ok=True)
    
    