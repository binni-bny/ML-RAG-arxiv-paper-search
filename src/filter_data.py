import json
import pandas as pd

INPUT = r"C:\Users\Binni\Downloads\archive (12)\arxiv-metadata-oai-snapshot.json"
OUTPUT = "data/arxiv_subset.csv"

KEEP_CATEGORIES = {"cs.AI", "cs.CL", "cs.LG"}
MIN_DATE = "2022-01-01"
MAX_PAPERS = 30000

rows = []
with open(INPUT, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        paper = json.loads(line)
        cats = set(paper["categories"].split())
        if cats & KEEP_CATEGORIES and paper["update_date"] >= MIN_DATE:
            rows.append({
                "id": paper["id"],
                "title": " ".join(paper["title"].split()),
                "abstract": " ".join(paper["abstract"].split()),
                "authors": paper["authors"],
                "categories": paper["categories"],
                "update_date": paper["update_date"],
            })
        if i % 500000 == 0:
            print(f"Scanned {i} lines, matched {len(rows)} so far...")

df = pd.DataFrame(rows)
print(f"Matched {len(df)} papers")

if len(df) > MAX_PAPERS:
    df = df.sample(MAX_PAPERS, random_state=42)

df.to_csv(OUTPUT, index=False)
print(f"Saved {len(df)} papers to {OUTPUT}")