import os
import time
import json
import random
import numpy as np
import pandas as pd
from . import config
from .utils_nlp import enrich_text_record

def avaliar_config(batch_size, sentiment_model, ner_model, emb_model):
    """
    Roda enriquecimento num mini-lote de teste e mede:
    - tempo de execução
    - 'qualidade' (proxy: % de linhas com pelo menos 1 entidade reconhecida)
    - custo (aproximado pelo batch_size aqui, mas isso pode virar uso de RAM)
    """
    silver_sample_path = os.path.join(config.BRONZE_DIR, "bronze.parquet")
    df = pd.read_parquet(silver_sample_path).head(batch_size)
    
    start = time.time()
    entidades_count = 0
    
    for _, row in df.iterrows():
        meta = enrich_text_record(
            text=row["texto"],
            sentiment_model=sentiment_model,
            ner_model=ner_model,
            emb_model=emb_model
        )
        if meta["entidades"]:
            entidades_count += 1
            
    elapsed = time.time() - start
    qualidade = entidades_count / max(len(df), 1)
    custo = batch_size
    
    return elapsed, qualidade, custo

def fitness(elapsed, qualidade, custo, alpha=0.5, beta=0.4, gamma=0.1):
    return alpha*(1/elapsed) + beta*qualidade - gamma*(custo/1000)

def run_optimizer():
    candidatos_modelo_sent = [
        config.DEFAULT_MODEL_SENTIMENT
    ]
    candidatos_modelo_ner = [
        config.DEFAULT_MODEL_NER
    ]
    candidatos_modelo_emb = [
        config.DEFAULT_MODEL_EMBEDDINGS
    ]
    candidatos_batch = [32, 64, 128, 256]

    tabu_list = []
    best_conf = None
    best_score = -np.inf

    for _ in range(10): 
        cand = (
            random.choice(candidatos_batch),
            random.choice(candidatos_modelo_sent),
            random.choice(candidatos_modelo_ner),
            random.choice(candidatos_modelo_emb)
        )
        if cand in tabu_list:
            continue

        batch_size, m_sent, m_ner, m_emb = cand
        elapsed, qualidade, custo = avaliar_config(batch_size, m_sent, m_ner, m_emb)
        score = fitness(elapsed, qualidade, custo)

        if score > best_score:
            best_score = score
            best_conf = {
                "batch_size": batch_size,
                "sentiment_model": m_sent,
                "ner_model": m_ner,
                "emb_model": m_emb,
                "elapsed": elapsed,
                "qualidade": qualidade,
                "custo": custo,
                "fitness": score
            }

        tabu_list.append(cand)
        if len(tabu_list) > 5:
            tabu_list.pop(0)

    with open(config.BEST_PARAMS_PATH, "w") as f:
        json.dump(best_conf, f, indent=2)

    print("Melhor config encontrada:")
    print(json.dumps(best_conf, indent=2))

if __name__ == "__main__":
    run_optimizer()