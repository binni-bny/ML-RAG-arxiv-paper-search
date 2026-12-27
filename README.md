# ML-RAG: Semantic Search over arXiv Papers

A semantic search assistant that finds relevant AI/ML research papers by **meaning**, not just keywords. Ask a question like *"How to reduce hallucination in LLMs?"* and it returns the most relevant arXiv papers with abstracts and links.

## Problem
Keyword search misses relevant papers that use different wording. This project retrieves papers using sentence embeddings, which is the retrieval step of a RAG (Retrieval-Augmented Generation) system.

## Dataset
- Source: [Cornell University arXiv dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv) (about 5.4 GB of metadata)
- Filtered to categories **cs.AI, cs.CL, cs.LG** from **2022 onward**, which gave 371,930 papers
- Randomly sampled **30,000 papers** (title, abstract, authors, categories, date)

## Approach
1. **Filter** the raw JSON line by line, so the 5 GB file never loads into memory (`src/filter_data.py`)
2. **Embed** title + abstract with `all-MiniLM-L6-v2` (sentence-transformers), giving 384-dimensional normalized vectors (`src/build_index.py`)
3. **Search**: embed the user's question, then rank papers by cosine similarity (a dot product on normalized vectors)
4. **App**: a Streamlit interface shows the top results with arXiv links (`app.py`)
## Architecture

```mermaid
flowchart LR
    A["arXiv dataset<br/>3M+ records, 5.4 GB"] --> B["filter_data.py<br/>cs.AI / cs.CL / cs.LG, 2022+"]
    B --> C["30,000 papers<br/>CSV"]
    C --> D["Embeddings<br/>all-MiniLM-L6-v2"]
    D --> E[("embeddings.npy<br/>30,000 x 384")]
    F["User question"] --> G["Embed question"]
    G --> H["Cosine similarity<br/>against all papers"]
    E --> H
    H --> I["Top-K papers<br/>with arXiv links"]
    I --> J["Streamlit app"]
```
## Tech stack
Python, pandas, NumPy, sentence-transformers, Streamlit

## Project structure
```
app.py                 Streamlit app
requirements.txt
data/
  embeddings.npy       precomputed embeddings (30,000 x 384)
  papers_indexed.csv   paper metadata
src/
  filter_data.py       filter the raw arXiv dump
  build_index.py       create embeddings
```

## How to run
```
pip install -r requirements.txt
streamlit run app.py
```
To rebuild the data, download the arXiv dataset from Kaggle, set the path in `src/filter_data.py`, then run `filter_data.py` and `build_index.py` in that order.

## Key learnings
- Handling a multi-GB file by streaming it instead of loading it
- Why semantic embeddings find related work that keyword matching misses
- Choosing a simple NumPy search over a vector database, because at 30K documents it is fast enough and has fewer dependencies

## Next steps
- Add an LLM step that writes an answer citing the retrieved papers (full RAG)
- Add PDF upload with question answering over the uploaded file
- Deploy a live demo