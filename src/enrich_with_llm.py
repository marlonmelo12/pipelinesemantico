import os
import pandas as pd
from . import config
from .utils_io import ensure_dirs, write_parquet_append
from .utils_nlp import enrich_text_record

def process_batch(df_batch: pd.DataFrame,
                  sentiment_model: str,
                  ner_model: str,
                  emb_model: str):
    """
    Aplica enrich_text_record linha a linha nesse lote.
    Retorna um novo DF com colunas enriquecidas.
    """
    enriched_rows = []
    for _, row in df_batch.iterrows():
        meta = enrich_text_record(
            text=row["texto"],
            sentiment_model=sentiment_model,
            ner_model=ner_model,
            emb_model=emb_model
        )
        enriched_rows.append({
            "id": row["id"],
            "texto": row["texto"],
            "sentimento_label": meta["sentimento_label"],
            "sentimento_score": meta["sentimento_score"],
            "entidades": meta["entidades"],
            "embedding": meta["embedding"],
        })
    return pd.DataFrame(enriched_rows)

def run_enrich(batch_size: int = config.DEFAULT_BATCH_SIZE,
               sentiment_model: str = config.DEFAULT_MODEL_SENTIMENT,
               ner_model: str = config.DEFAULT_MODEL_NER,
               emb_model: str = config.DEFAULT_MODEL_EMBEDDINGS):
    ensure_dirs()
    bronze_path = os.path.join(config.BRONZE_DIR, "bronze.parquet")
    silver_out = os.path.join(config.SILVER_DIR, "silver.parquet")
    
    bronze_df = pd.read_parquet(bronze_path)
    
    for start in range(0, len(bronze_df), batch_size):
        end = start + batch_size
        batch_df = bronze_df.iloc[start:end]
        
        enriched_df = process_batch(
            batch_df, 
            sentiment_model,
            ner_model,
            emb_model
        )
        
        write_parquet_append(enriched_df, silver_out)
        
if __name__ == "__main__":
    run_enrich()