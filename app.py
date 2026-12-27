import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="arXiv Research Assistant", page_icon="📚", layout="wide")


@st.cache_resource
def load_resources():
    df = pd.read_csv("data/papers_indexed.csv", dtype=str)
    emb = np.load("data/embeddings.npy")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return df, emb, model


df, emb, model = load_resources()

st.title("📚 arXiv Research Assistant")
st.caption(f"Semantic search over {len(df):,} AI/ML/NLP papers (cs.AI, cs.CL, cs.LG, 2022 onward)")

top_k = st.sidebar.slider("Number of papers", 3, 10, 5)
st.sidebar.markdown("**Try asking:**")
st.sidebar.markdown("- How to reduce hallucination in LLMs?\n- Methods for fairness in machine learning\n- Efficient fine-tuning of language models")

query = st.text_input("Ask a research question", placeholder="e.g. How do retrieval-augmented models reduce hallucination?")

if query:
    q = model.encode([query], normalize_embeddings=True)[0]
    scores = emb @ q
    best = np.argsort(-scores)[:top_k]

    for i in best:
        row = df.iloc[i]
        st.subheader(row["title"])
        st.caption(f"{row['authors']}  |  {row['update_date']}  |  {row['categories']}")
        st.write(row["abstract"][:700] + ("..." if len(row["abstract"]) > 700 else ""))
        st.markdown(f"[Open on arXiv](https://arxiv.org/abs/{row['id']})  ·  similarity: {scores[i]:.2f}")
        st.divider()