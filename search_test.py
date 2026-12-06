import csv
import chromadb
from sentence_transformers import SentenceTransformer

# Replace these with questions YOUR books can answer.
# Use ones where you already know roughly where the answer lives.
QUESTIONS = [
    "What is the standard deviation?",
    "How is the median different from the mean?",
    "What is a trimmed mean?",
    "What is the interquartile range?",
    "How do you define a percentile?",
    "Why is the median robust to outliers?",
    "What is the median absolute deviation?",
    "What does a boxplot show?",
    "What is variance?",
    "Who won the 2018 football world cup?",  # off-topic on purpose
]

N_RESULTS = 3

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("textbooks")

rows = []
for q in QUESTIONS:
    q_vec = model.encode([q], normalize_embeddings=True).tolist()
    res = collection.query(query_embeddings=q_vec, n_results=N_RESULTS)

    print("\n" + "=" * 70)
    print("Q:", q)
    for i in range(N_RESULTS):
        meta = res["metadatas"][0][i]
        dist = res["distances"][0][i]
        text = res["documents"][0][i].replace("\n", " ")
        print(f"\n  #{i+1} (distance {dist:.3f}) {meta['source']} | page {meta['page']}")
        print("  " + text[:250])
        rows.append([q, i + 1, round(dist, 3), meta["source"], meta["page"], text[:250], ""])

with open("search_results.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["question", "rank", "distance", "source", "page", "snippet", "relevant (y/n)"])
    writer.writerows(rows)

print("\nSaved search_results.csv")