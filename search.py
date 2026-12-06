import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("textbooks")

question = "What is ac?"
q_vec = model.encode([question], normalize_embeddings=True).tolist()

results = collection.query(query_embeddings=q_vec, n_results=3)

for i in range(3):
    meta = results["metadatas"][0][i]
    dist = results["distances"][0][i]
    print(f"\n#{i+1} (distance {dist:.3f}) {meta['source']} | page {meta['page']}")
    print(results["documents"][0][i][:300])