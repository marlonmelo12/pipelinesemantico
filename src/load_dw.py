import os
import pandas as pd
from . import config
from .utils_io import ensure_dirs

def run_load_dw():
    ensure_dirs()
    
    silver_path = os.path.join(config.SILVER_DIR, "silver.parquet")
    gold_out = os.path.join(config.GOLD_DIR, "gold.parquet")
    
    df = pd.read_parquet(silver_path)
    
    gold_df = df[[
        "id",
        "texto",
        "sentimento_label",
        "sentimento_score",
        "entidades"
    ]].copy()
    
    gold_df.to_parquet(gold_out, index=False)
    
if __name__ == "__main__":
    run_load_dw()
