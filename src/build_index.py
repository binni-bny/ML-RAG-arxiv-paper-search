import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

CSV_PATH = "data/arxiv_subset.csv"
MODEL_NAME = "all-MiniLM-L6-v2"

# dtype=str keeps ids like 2201.00010 from losing trailing zeros
df = pd.read_csv(CSV_PATH, dtype=str).dropna(subset=["title", "abstract"])
df = df.reset_index(drop=True)
print(f"Loaded {len(df)} papers")

texts = (df["title"] + ". " + df["abstract"]).tolist()

model = SentenceTransformer(MODEL_NAME)
embeddings = model.encode(
    texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
)

np.save("data/embeddings.npy", embeddings.astype("float32"))
df.to_csv("data/papers_indexed.csv", index=False)
print(f"Done. Saved embeddings with shape {embeddings.shape}")