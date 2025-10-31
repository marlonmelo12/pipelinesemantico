import os
import pandas as pd
from . import config
from .utils_io import ensure_dirs, read_jsonl_in_chunks, write_parquet_append

def run_ingest(input_path: str):
    """
    Lê dados crus e salva em bronze/bronze.parquet normalizado
    com colunas [id, texto].
    """
    ensure_dirs()
    bronze_out = os.path.join(config.BRONZE_DIR, "bronze.parquet")
    
    for chunk_df in read_jsonl_in_chunks(input_path, chunk_size=10000):
        expected_cols = ["id", "texto"]
        cols = {c.lower(): c for c in chunk_df.columns}
        tmp = pd.DataFrame()
        
        if "id" in chunk_df.columns:
            tmp["id"] = chunk_df["id"]
        elif "id" in cols:
            tmp["id"] = chunk_df[cols["id"]]
        else:
            tmp["id"] = range(len(chunk_df))
            
        if "texto" in chunk_df.columns:
            tmp["texto"] = chunk_df["texto"]
        elif "text" in chunk_df.columns:
            tmp["texto"] = chunk_df["text"]
        else:
            continue
        
        write_parquet_append(tmp, bronze_out)
        
if __name__ == "__main__":
    import sys
    input_file = sys.argv[1]
    run_ingest(input_file)