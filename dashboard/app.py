import pandas as pd
import ast
from collections import Counter
import streamlit as st
import matplotlib.pyplot as plt
import os
import json

GOLD_PATH = "../data/gold/gold.parquet"
BEST_PARAMS_PATH = "../best_params.json"

@st.cache_data
def load_data():
    df = pd.read_parquet(GOLD_PATH)
    return df

def normalize_entities(val):
    if isinstance(val, str):
        try:
            return ast.literal_eval(val)
        except:
            return []
    if isinstance(val, list):
        return val
    return []

def load_best_params():
    if os.path.exists(BEST_PARAMS_PATH):
        with open(BEST_PARAMS_PATH, "r") as f:
            return json.load(f)
    return None

def main():
    st.title("Painel Semântico - Prova de Conceito")
    
    df = load_data()
    
    st.subheader("Parâmetros Ótimos (GWO-TS)")
    best = load_best_params()
    if best:
        st.json(best)
    else:
        st.write("Ainda não há parâmetro otimizados salvos.")
    
    st.subheader("Resumo Geral")
    st.write(f"Total de registros analisados: {len(df)}")

    st.subheader("Distribuição de Sentimento")
    sent_counts = df["sentimento_label"].value_counts()
    st.bar_chart(sent_counts)

    st.subheader("Exemplos por Sentimento")
    selected_sent = st.selectbox(
        "Filtrar por sentimento:",
        options=sent_counts.index.tolist()
    )

    st.dataframe(
        df[df["sentimento_label"] == selected_sent][
            ["id", "texto", "sentimento_score"]
        ].sort_values(by="sentimento_score", ascending=False).head(20)
    )

    st.subheader("Entidades mais Frequentes")
    all_ents = []
    for ents in df["entidades"]:
        for e in normalize_entities(ents):
            word = e.get("word", "").lower()
            if word:
                all_ents.append(word)

    common_ents = Counter(all_ents).most_common(15)
    ents_df = pd.DataFrame(common_ents, columns=["entidade", "freq"])
    st.table(ents_df)

    st.subheader("Busca Textual (full-text)")
    query = st.text_input("Buscar textos que contenham a palavra/frase:")
    if query:
        results = df[df["texto"].str.contains(query, case=False, na=False)][
            ["id", "texto", "sentimento_label", "sentimento_score"]
        ].head(30)
        st.write(f"{len(results)} resultados encontrados (mostrando top 30):")
        st.dataframe(results)

if __name__ == "__main__":
    main()
