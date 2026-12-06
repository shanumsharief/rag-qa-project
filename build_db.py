import json
import chromadb
from sentence_transformers import SentenceTransformer

# 1. Load chunks from Day 2
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)
print(f"Loaded {len(chunks)} chunks")

# 2. Load the same embedding model as Day 3
model = SentenceTransformer("all-MiniLM-L6-v2")
texts = [c["text"] for c in chunks]
embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

# 3. Create a database that is saved to disk in the folder "chroma_db"
client = chromadb.PersistentClient(path="chroma_db")

# Start fresh each run so you never get duplicates
try:
    client.delete_collection("textbooks")
except Exception:
    pass

collection = client.create_collection(
    name="textbooks",
    metadata={"hnsw:space": "cosine"},
)

# 4. Add everything in batches
BATCH = 500
for start in range(0, len(chunks), BATCH):
    end = start + BATCH
    collection.add(
        ids=[f"chunk_{i}" for i in range(start, min(end, len(chunks)))],
        documents=texts[start:end],
        embeddings=embeddings[start:end].tolist(),
        metadatas=[
            {"source": c["source"], "page": c["page"]}
            for c in chunks[start:end]
        ],
    )

print(f"Stored {collection.count()} chunks in Chroma")
