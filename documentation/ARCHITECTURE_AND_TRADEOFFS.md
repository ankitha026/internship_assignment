# ERP AI Assistant — Architecture & Tradeoffs

---

## High-Level Architecture

```
  User (Browser / cURL)
         |
         |  HTTP POST /chat   or   GET /forecast
         v
  +-----------------------------------------------------+
  |              FastAPI  (port 8000)                   |
  |                                                     |
  |   /health     /chat            /forecast            |
  +------------------+----------------------------------+
                     |
          +----------+-----------+
          |                      |
          v                      v
  +---------------+    +-----------------+
  |  Chat         |    |  Forecast        |
  |  Orchestrator |    |  Engine          |
  |               |    |  (pandas +       |
  |  Step 1:      |    |   weighted       |
  |  Ambiguity    |    |   moving avg)    |
  |  detection    |    +--------+---------+
  |               |             |
  |  Step 2:      |       data/clean/
  |  Query Engine |       sales.csv
  |  (pandas)     |
  |               |
  |  Step 3:      |
  |  FAISS search |<----- FAISS index (.cache/faiss/)
  |               |            |
  |  Step 4:      |            | built from
  |  LLM answer   |<-- Ollama ( gemma:2b)
  |  generation   |
  +---------------+
          |
          v
   ChatResponse
   { answer, confidence, citations,
     needs_clarification, insufficient_data }


  DATA PIPELINE  (runs once at startup)
  ──────────────────────────────────────
  data/mock/*.csv
       |
       v  cleaning.py  (dedup, canonicalise, impute nulls)
  data/clean/*.csv
       |
       v  doc_builder.py  (row -> text + metadata)
  ~1200 text documents
       |
       v  vector_store.py  (embed -> FAISS index)
  .cache/faiss/


  OLLAMA  (localhost:11434)
  ─────────────────────────
  gemma:2b   -- text generation
  nomic-embed-text (768-dim)  -- embeddings
       └── fallback: HuggingFace all-MiniLM-L6-v2 (384-dim)
```

---

## How a Chat Request Flows

When you send `POST /chat` with a question:

**1. Ambiguity check**
The orchestrator looks at the query before doing anything else. If it is too vague (no product, no dataset, just "show me status"), it returns a clarification question instead of guessing. If the user replies, their answer is merged with the original query before retrying.

**2. Structured Query Engine (pandas)**
If the question is analytical — totals, rankings, breakdowns, filters, trends — it goes directly to the Query Engine, which reads `data/clean/*.csv` with pandas and returns an exact answer. No LLM involved. This covers: aggregations, top-N products, group-by employee, date-range filters, derived metrics like commission rate.

**3. FAISS vector search**
For qualitative and lookup questions, the system embeds the query and finds the top-20 most similar document chunks from the index. It then filters by dataset and product using metadata to drop irrelevant hits.

**4. LLM grounded generation**
The top-5 filtered documents are sent to Ollama as context. The LLM is instructed to answer only from those documents — not from its own knowledge. If the retrieval score is weak (L2 distance > 1.25), the system returns "insufficient data" without calling the LLM at all.

**5. Response**
Every answer includes a confidence level (high / medium / low), citations (dataset, record ID, score, snippet), and an insufficient_data flag.

---

## Model Choices

### Chat model —  gemma:2b (lightweight)

| gemma:2b |
|---|---|
| Better reasoning, handles complex questions | Very fast, low RAM (~1.5 GB) |

The model runs fully locally via Ollama — no API keys, no cloud cost, no data leaving the machine.

**Why not GPT-4 / Claude?**
For structured ERP data (sums, counts, rankings), even GPT-4 cannot reliably aggregate 300 rows in context. That problem is solved by pandas, not by a better model. The LLM is only invoked for qualitative questions where language understanding genuinely adds value.

### Embedding model — nomic-embed-text (primary)

768-dimensional embeddings, runs via Ollama. Higher semantic resolution than the 384-dim fallback, which means better retrieval accuracy when matching queries to document chunks.

If Ollama is unavailable, the system automatically falls back to `all-MiniLM-L6-v2` from HuggingFace (no internet needed after first download). A dimension guard detects if the cached index was built with a different model and rebuilds it transparently.

---

## Key Tradeoffs

### Hybrid (pandas + LLM) vs Pure LLM

A pure LLM approach fails for aggregation queries because:
- LLM context holds ~15 rows; aggregation needs all 300
- LLMs make arithmetic errors on large numeric sets
- Retrieval can pull from the wrong dataset before the LLM even sees the data

The pandas engine is exact and deterministic. The LLM is reserved for questions that actually need language understanding.

### FAISS vs a managed vector database

FAISS is two local files. Zero infrastructure, works offline, fast for ~1200 documents. A managed database (Chroma, Pinecone, Weaviate) adds metadata filtering, multi-tenancy, and scaling — none of which are needed here. Adding one would be over-engineering.

### Rule-based intent classification vs NLP classifier

Intent routing uses keyword sets (_RANK, _TEMPORAL, _AGGREGATE, etc.). Simple, transparent, and fast. A trained NLP classifier would handle edge cases better but requires training data, a model artefact, and retraining when new query types are added. For 9 intent classes with clear linguistic signals, keyword routing is the right tool.

### Grounded answers vs free generation

The LLM is explicitly forbidden from going beyond the retrieved documents. This means some questions get "insufficient data" instead of a plausible-sounding answer. In an ERP context, a wrong stock count or commission figure is worse than no answer — so the system refuses rather than hallucinating.

### Startup pre-initialisation vs lazy loading

The data pipeline, embedding model, and FAISS index all load at server startup. This means any misconfiguration (missing Ollama model, incompatible index) fails immediately at boot rather than surfacing on the first user query. First requests are fast; cold start takes a few seconds.
