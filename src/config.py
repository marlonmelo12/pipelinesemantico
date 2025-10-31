"""
Centraliza caminhos e parametros padrões

"""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
BRONZE_DIR = os.path.join(DATA_DIR, "bronze")
SILVER_DIR = os.path.join(DATA_DIR, "silver")
GOLD_DIR = os.path.join(DATA_DIR, "gold")

DEFAULT_BATCH_SIZE = 128

DEFAULT_MODEL_SENTIMENT = "nlptown/bert-base-multilingual-uncased-sentiment"
DEFAULT_MODEL_NER = "Davlan/bert-base-multilingual-cased-ner-hrl"
DEFAULT_MODEL_EMBEDDINGS = "sentence-transformers/all-MiniLM-L6-v2"

BEST_PARAMS_PATH = os.path.join(BASE_DIR, "best_params.json")