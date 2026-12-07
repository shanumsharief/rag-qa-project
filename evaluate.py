import csv
import re
import chromadb
from sentence_transformers import SentenceTransformer

K = 3                    # how many chunks to retrieve per question
DISTANCE_CUTOFF = 0.7    # above this, the system should say "I don't know"
KEYWORD_THRESHOLD = 0.5  # share of answer keywords a chunk must contain

STOP = set("""
that this with from which when what have been they them their there than then
into only also such some other more most about each over under while where
would could should does doing being those these your will
""".split())


def keywords(text):
    words = re.findall(r"[a-z]+", text.lower())
    return {w for w in words if len(w) > 3 and w not in STOP}


def overlap(expected_kw, chunk_text):
    if not expected_kw:
        return 0.0
    chunk_kw = keywords(chunk_text)
    return len(expected_kw & chunk_kw) / len(expected_kw)


embedder = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.PersistentClient(path="chroma_db").get_collection("textbooks")

with open("eval_set.csv", newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

results = []
page_hits = kw_hits = either_hits = 0
answerable = unanswerable = unans_correct = 0

for row in rows:
    q = row["question"].strip()
    q_vec = embedder.encode([q], normalize_embeddings=True).tolist()
    res = collection.query(query_embeddings=q_vec, n_results=K)

    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]
    top_dist = dists[0]

    if row["type"].strip() == "unanswerable":
        unanswerable += 1
        ok = top_dist > DISTANCE_CUTOFF
        unans_correct += ok
        print(f"[{'PASS' if ok else 'FAIL'}] #{row['id']} (unanswerable) top distance {top_dist:.3f}")
        results.append([row["id"], q, "unanswerable", round(top_dist, 3), "", "", "", ok])
        continue

    answerable += 1
    expected_kw = keywords(row["expected_answer"])
    exp_source = row["source"].strip()
    try:
        exp_page = int(row["page"])
    except ValueError:
        exp_page = None

    page_hit = any(m["source"] == exp_source and m["page"] == exp_page for m in metas)
    best_overlap = max(overlap(expected_kw, d) for d in docs)
    kw_hit = best_overlap >= KEYWORD_THRESHOLD

    page_hits += page_hit
    kw_hits += kw_hit
    either_hits += (page_hit or kw_hit)

    status = "PASS" if (page_hit or kw_hit) else "FAIL"
    print(f"[{status}] #{row['id']} page_hit={page_hit} keyword_overlap={best_overlap:.2f} top distance {top_dist:.3f}")
    results.append([row["id"], q, "answerable", round(top_dist, 3), page_hit, kw_hit, round(best_overlap, 2), page_hit or kw_hit])

print("\n" + "=" * 50)
print(f"Answerable questions: {answerable}")
print(f"  Page hit @{K}:       {page_hits}/{answerable} = {page_hits / answerable:.0%}")
print(f"  Keyword hit @{K}:    {kw_hits}/{answerable} = {kw_hits / answerable:.0%}")
print(f"  Either (overall):   {either_hits}/{answerable} = {either_hits / answerable:.0%}")
print(f"Unanswerable correctly flagged: {unans_correct}/{unanswerable}")

with open("eval_results.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "question", "type", "top_distance", "page_hit", "keyword_hit", "best_overlap", "pass"])
    writer.writerows(results)
print("\nSaved eval_results.csv")