# RAG Q&A over my textbooks

A question-answering system that searches my course textbooks and answers
with cited sources (book and page). If the books don't contain the answer,
it says so instead of guessing.

## How it works

PDFs → split into chunks → embeddings → Chroma vector DB
Question → embed → find closest chunks → Gemini writes answer using only those chunks

| Step | File | What it does |
|------|------|--------------|
| 1 | `load_and_chunk.py` | Extracts text from PDFs, splits into ~800-character chunks |
| 2 | `embed_chunks.py` | Turns chunks into vectors (all-MiniLM-L6-v2) |
| 3 | `build_db.py` | Stores chunks and vectors in Chroma |
| 4 | `search_test.py` | Runs test questions and saves results for manual checking |
| 5 | `answer.py` | Retrieves chunks and asks Gemini to answer from them |

## Setup

```bash
pip install pypdf langchain-text-splitters sentence-transformers numpy chromadb google-genai python-dotenv
```
Put PDFs in `data/`, create a `.env` with `GEMINI_API_KEY` and `GEMINI_MODEL`, then run:
```bash
python load_and_chunk.py
python build_db.py
python answer.py
```

## Results so far

- Data: <number> chunks from <number> textbooks
- Retrieval check (10 questions, judged by hand): <X>/9 on-topic questions had a relevant chunk in the top 3
- Precision@3: about <X>% of retrieved chunks were relevant
- Off-topic question had distance ~0.94 vs 0.29 to 0.58 for on-topic ones,
  so a cutoff of 0.7 lets the system answer "I don't know"

## What I learned / what broke

- <e.g. Chunks that cut a definition in half hurt retrieval>
- <e.g. Repeated page headers add noise to chunks>
- <e.g. Very short questions like "what is mean" get higher distances>
- <e.g. Glossary-style chunks match many questions only loosely>

## Next steps

- Build a 20-question evaluation set and track accuracy
- Test chunk size and overlap, remove repeated headers
- Wrap it in a FastAPI endpoint and deploy it