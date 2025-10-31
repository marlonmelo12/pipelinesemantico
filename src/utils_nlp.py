from transformers import pipeline
from sentence_transformers import SentenceTransformer
import numpy as np

_sentiment_pipeline = None
_ner_pipeline = None
_embedding_model = None

def get_sentiment_pipeline(model_name: str):
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        _sentiment_pipeline = pipeline("sentiment-analysis", model=model_name)
    return _sentiment_pipeline

def get_ner_pipeline(model_name: str):
    global _ner_pipeline
    if _ner_pipeline is None:
        _ner_pipeline = pipeline("ner", model=model_name, grouped_entities=True)
    return _ner_pipeline

def get_embedding_model(model_name: str):
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(model_name)
    return _embedding_model

def _map_multilingual_stars_to_label(star_label: str) -> str:
    """
    Converte as labels '1 star', '2 stars', ... '5 stars'
    em uma classe semântica POSITIVO / NEUTRO / NEGATIVO.
    """
    sl = star_label.lower()
    if "1" in sl or "2" in sl:
        return "NEGATIVO"
    if "3" in sl:
        return "NEUTRO"
    return "POSITIVO"

def enrich_text_record(text: str,
                       sentiment_model: str,
                       ner_model: str,
                       emb_model: str):
    """
    Recebe um texto cru e retorna:
    - sentimento_label (POSITO / NEUTRO / NEGATIVO)
    - sentimento_score (confiança)
    - entidades extraídas
    - embedding (vetor numérico)
    """
    sent_pipe = get_sentiment_pipeline(sentiment_model)
    ner_pipe = get_ner_pipeline(ner_model)
    emb_mod = get_embedding_model(emb_model)

    sent_res = sent_pipe(text)[0]
    raw_label = sent_res["label"]         
    sentimento_label = _map_multilingual_stars_to_label(raw_label)
    sentimento_score = float(sent_res["score"])

    ner_res = ner_pipe(text)
    entidades = [
        {"entity_group": ent.get("entity_group"), "word": ent.get("word")}
        for ent in ner_res
    ]

    emb_vec = emb_mod.encode([text])[0]  
    emb_vec = emb_vec.astype(float).tolist()

    return {
        "sentimento_label": sentimento_label,
        "sentimento_score": sentimento_score,
        "entidades": entidades,
        "embedding": emb_vec,
    }
