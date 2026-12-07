import sys
import csv
import chromadb
from sentence_transformers import SentenceTransformer

qid = sys.argv[1]
with open("eval_set.csv", newline="", encoding="utf-8-sig") as f:
    row = next(r for r in csv.DictReader(f) if r["id"] == qid)

print("Q:", row["question"])
print("EXPECTED:", row["expected_answer"], "|", row["source"], "page", row["page"])

model = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.PersistentClient(path="chroma_db").get_collection("textbooks")
q_vec = model.encode([row["question"]], normalize_embeddings=True).tolist()
res = collection.query(query_embeddings=q_vec, n_results=3)

for i in range(3):
    m = res["metadatas"][0][i]
    print(f"\n--- #{i+1} | distance {res['distances'][0][i]:.3f} | {m['source']} | page {m['page']} ---")
    print(res["documents"][0][i])