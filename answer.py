import os
import time
import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL")
if not API_KEY or not MODEL:
    raise SystemExit("Set GEMINI_API_KEY and GEMINI_MODEL in your .env file")

N_RESULTS = 4
DISTANCE_CUTOFF = 0.7   # from Day 5: on-topic about 0.3 to 0.6, off-topic about 0.94

embedder = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.PersistentClient(path="chroma_db").get_collection("textbooks")
client = genai.Client(api_key=API_KEY)


def retrieve(question):
    q_vec = embedder.encode([question], normalize_embeddings=True).tolist()
    res = collection.query(query_embeddings=q_vec, n_results=N_RESULTS)
    hits = []
    for i in range(len(res["documents"][0])):
        hits.append({
            "text": res["documents"][0][i],
            "source": res["metadatas"][0][i]["source"],
            "page": res["metadatas"][0][i]["page"],
            "distance": res["distances"][0][i],
        })
    return hits


def build_prompt(question, hits):
    context = ""
    for n, h in enumerate(hits, start=1):
        context += f"[{n}] ({h['source']}, page {h['page']})\n{h['text']}\n\n"
    return (
        "You are a study assistant. Answer the question using ONLY the context below.\n"
        "If the context does not contain the answer, reply exactly: "
        "I don't know based on the textbooks.\n"
        "Mention which sources you used, like [1] or [2].\n\n"
        f"CONTEXT:\n{context}"
        f"QUESTION: {question}\n\nANSWER:"
    )


def call_llm(prompt):
    # One small function, so you can swap providers later
    for attempt in range(3):
        try:
            response = client.models.generate_content(model=MODEL, contents=prompt)
            return response.text
        except Exception as e:
            print(f"(LLM call failed: {e}. Retrying in 20s...)")
            time.sleep(20)
    return "Sorry, the LLM call failed three times."


def ask(question):
    hits = retrieve(question)
    if hits[0]["distance"] > DISTANCE_CUTOFF:
        return "I don't know based on the textbooks.", hits
    return call_llm(build_prompt(question, hits)), hits


if __name__ == "__main__":
    print("Ask a question (or type 'quit').")
    while True:
        q = input("\nQ: ").strip()
        if q.lower() in ("quit", "exit", ""):
            break
        answer, hits = ask(q)
        print("\nA:", answer)
        print("\nSources:")
        for n, h in enumerate(hits, start=1):
            print(f"  [{n}] {h['source']} | page {h['page']} | distance {h['distance']:.3f}")