<p align="center">
  <img src="frontend/public/favicon.svg" width="80" alt="QueryForge Logo"/>
</p>

<h1 align="center">QueryForge: Enterprise RAG and Evaluation Platform</h1>

<p align="center">
  <strong>A complete, end-to-end RAG application &amp; experimentation project — from PDF ingestion, custom NLP, and a full-stack React + FastAPI app to multi-architecture &amp; multi-model benchmarking on LangSmith</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/Firebase-FFCA28?style=for-the-badge&logo=firebase&logoColor=black" alt="Firebase"/>
  <img src="https://img.shields.io/badge/Groq-openai%2Fgpt--oss--20b-FF6600?style=for-the-badge" alt="Groq LLM"/>
  <img src="https://img.shields.io/badge/LangSmith-Traced_%26_Evaluated-1C3C3C?style=for-the-badge" alt="LangSmith"/>
  <img src="https://img.shields.io/badge/Vite-8-646CFF?style=for-the-badge&logo=vite&logoColor=white" alt="Vite"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/RAG-Hybrid_%2B_CrossEncoder_Reranker-purple?style=flat-square" alt="RAG"/>
  <img src="https://img.shields.io/badge/Observability-LangSmith-blue?style=flat-square" alt="Observability"/>
</p>

---

## Table of Contents

1. [Overview](#1-overview)
2. [System Architecture](#2-system-architecture)
3. [Application Screenshots](#3-application-screenshots)
4. [Project Structure](#4-project-structure)
5. [Access Control & Firestore Data Schema](#5-access-control--firestore-data-schema)
6. [NLP Pipeline Deep Dive](#6-nlp-pipeline-deep-dive)
7. [RAG Architectures Compared](#7-rag-architectures-compared)
8. [LangSmith Evaluation & Multi-Model Experimentation](#8-langsmith-evaluation--multi-model-experimentation)
9. [Why LangChain + LangGraph](#9-why-langchain--langgraph)
10. [API Reference](#10-api-reference)
11. [Getting Started](#11-getting-started)
12. [Future Deployment (Docker & Hugging Face Spaces)](#12-future-deployment-docker--hugging-face-spaces)

---

## 1. Overview

**QueryForge: Enterprise RAG and Evaluation Platform** is a complete **end-to-end application and experimentation project** for Retrieval-Augmented Generation (RAG). It covers the full lifecycle in one repository: multi-format document ingestion, custom NLP preprocessing, vector + lexical indexing, a JWT-authenticated FastAPI backend with per-user token rate limiting, a React chat UI with structured Markdown output and page-level citations, live LangSmith tracing, and systematic experimentation across **5 RAG architectures** and **multiple LLMs**.

Instead of guessing which RAG setup works best, this project empirically benchmarks all 5 architectures on LangSmith (`handbook_rag_eval`) and deploys the winning **Hybrid + Cross-Encoder Re-ranker (`hybrid_rerank`)** pipeline in production.

### Key Highlights

* **Hybrid + Re-ranker Production RAG (`RAG_MODE=hybrid_rerank`)**: Combines dense semantic search (`all-MiniLM-L6-v2` in ChromaDB) with sparse lexical search (`BM25Okapi`) via **Reciprocal Rank Fusion (RRF)**, followed by a neural **Cross-Encoder Reranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) with calibrated match scores and relevance thresholding (`RAG_MIN_SCORE=0.25`).
* **Custom NLP Pipeline**: Query intent routing, fuzzy typo correction (`difflib`), stopword removal and stemming, HR acronym expansion (`PTO`, `FMLA`, `WFH`, `COBRA`), and policy topic metadata enrichment.
* **Page-Level Deduplicated Citations**: Multiple retrieved chunks from the same PDF page are grouped into a single citation badge showing the highest match score and combined page excerpts in an interactive citation drawer.
* **Structured Markdown Output**: Assistant responses render formatted headings, bold text, bullet/numbered lists, tables, and inline `[1]`, `[2]` citations cleanly via `react-markdown` and `remark-gfm`.
* **Role-Based Upload, Private Chat Isolation & Per-User Token Quotas**: Only **Supervisors** can upload and ingest PDFs (`POST /api/documents/upload`), while both **Supervisors** and **Employees** can query all uploaded documents. Every chat session is strictly user-scoped, and every user (Employee or Supervisor) has an isolated daily token quota (`USER_DAILY_TOKEN_LIMIT=50000`) enforced atomically via Firestore transactions (`429 Too Many Requests` when exhausted).
* **5 Benchmarked RAG Architectures + Multi-Model Experimentation**: `basic_rag`, `vectorless_rag`, `hybrid_rag`, `hybrid_rerank_rag`, and `agentic_hybrid_rag` (LangGraph) implemented and evaluated on LangSmith, with support for benchmarking multiple Groq LLMs (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`).

---

## 2. System Architecture

```mermaid
graph TD
    subgraph Frontend ["Frontend (React 19 + Vite 8)"]
        UI["App.jsx + ReactMarkdown + remark-gfm"]
        Drawer["Citation Preview Drawer"]
    end

    subgraph Backend ["Backend (FastAPI + JWT)"]
        API["backend/main.py"]
        Auth["JWT Auth + BCrypt"]
        Ingest["_ingest_pdf_sync (Supervisor Only)"]
    end

    subgraph NLP ["NLP & Retrieval Layer (src/)"]
        Intent["classify_query_intent()"]
        Typo["BM25Index.correct_query()"]
        Expand["expand_query_with_synonyms()"]
        Dense["RAGRetriever (ChromaDB Cosine)"]
        Sparse["BM25Index (BM25Okapi)"]
        RRF["hybrid_rrf_retrieve()"]
        Rerank["CrossEncoderReranker"]
    end

    subgraph Generation ["LLM & Observability"]
        Groq["GroqLLM (openai/gpt-oss-20b)"]
        LS["LangSmith (@traceable + tracing_context)"]
    end

    subgraph Storage ["Persistence"]
        Chroma["ChromaDB (data/vector_store)"]
        Firestore["Firebase Cloud Firestore"]
    end

    UI <-->|"REST + Bearer JWT"| API
    API --> Auth
    API --> Ingest
    Ingest -->|"split_text_structure_aware + extract_policy_metadata"| Chroma
    Ingest -->|"bm25_index.refresh()"| Sparse
    API --> Intent --> Typo --> Expand
    Expand --> Dense & Sparse
    Dense <--> Chroma
    Dense & Sparse --> RRF --> Rerank --> Groq
    API <-->|"Users, Chats, Messages"| Firestore
    API -.->|"Traces & Metadata"| LS
```

---

## 3. Application Screenshots

### Supervisor Home — Welcome Screen & Ingestion Console
Supervisors have access to the PDF ingestion console in the sidebar alongside quick-start policy prompts.

![Supervisor Home](docs/screenshots/supervisor_home.png)

### Supervisor View — Structured Markdown & Page-Level Citations
Assistant responses render structured Markdown with bold headings, bullet lists, and deduplicated page-level citation badges (`p. 15`, `p. 16`).

![Supervisor View](docs/screenshots/query_supervisor.png)

### Employee View — Typo Correction & Markdown Table Output
Employees can query all uploaded handbooks (including queries with typos like `"meel and rast brakes"`) and receive structured Markdown tables with page-level citations, while the upload console is hidden.

![Employee View](docs/screenshots/query_employee.png)

### Edge Case — Partial Out-of-Scope Abstention & Grounded Policy Answer
When given a mixed query with typos and an out-of-scope question (`"whts 5+5 and whats the leave policy"`), the system refuses to hallucinate on `"5+5"` while accurately answering the leave policy with a single relevant page citation (`p. 23`).

![Edge Case Partial Abstention](docs/screenshots/edge_case_partial_abstention.png)

---

## 4. Project Structure

```text
QueryForge/
├── backend/
│   ├── main.py                      # FastAPI server, JWT auth, chat CRUD, PDF ingestion, RAG routing
│   ├── seed.py                      # Seeds default Supervisor & Employee users into Firestore
│   └── token_limiter.py             # Per-user Firestore transactional daily token quota manager
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Document loaders (PDF, TXT, CSV, XLSX, DOCX, JSON)
│   ├── embeddings.py                # SentenceTransformer embedding manager & text splitter
│   ├── nlp_utils.py                 # Intent classification, HR synonyms, structure-aware chunking
│   ├── pipeline.py                  # GroqLLM wrapper & AdvancedRAGPipeline
│   ├── rag_architectures.py         # BM25Index, CrossEncoderReranker, Hybrid RRF, AgenticHybridRAG
│   ├── search.py                    # ChromaDB dense cosine retriever
│   ├── token_usage.py               # ContextVar accumulator for LLM token usage across RAG calls
│   └── vectorstore.py               # ChromaDB PersistentClient & deterministic chunk IDs
├── scripts/
│   ├── evaluate_rag.py              # LangSmith evaluation across architectures & LLMs
│   └── tune_hyperparams.py          # 4-config hyperparameter tuning script on LangSmith
├── tests/
│   └── test_token_limiter.py        # Unit & FastAPI endpoint tests for per-user token quotas
├── frontend/
│   ├── public/
│   │   └── favicon.svg
│   ├── src/
│   │   ├── App.jsx                  # Main React UI (auth, chat, upload, Markdown, citations)
│   │   ├── index.css                # Styling & dark theme tokens
│   │   └── main.jsx                 # React entry point
│   ├── .env.example
│   ├── .gitignore
│   ├── .oxlintrc.json
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js
├── docs/
│   ├── comparison/
│   │   ├── langsmith_feedback_comparison.png
│   │   ├── langsmith_latency_tokens_comparison.png
│   │   ├── langsmith_llm_feedback_latency_comparison.png
│   │   ├── langsmith_llm_tokens_error_comparison.png
│   │   ├── langsmith_tuning_feedback_latency_comparison.png
│   │   └── langsmith_tuning_tokens_error_comparison.png
│   └── screenshots/
│       ├── edge_case_partial_abstention.png
│       ├── query_employee.png
│       ├── query_supervisor.png
│       └── supervisor_home.png
├── data/                            # Source PDFs and ChromaDB vector store (gitignored)
├── .env.example
├── .gitignore
├── .python-version
├── Dockerfile                       # Container image definition for future cloud deployment
├── pyproject.toml
├── README.md
└── requirements.txt
```

---

## 5. Access Control & Firestore Data Schema

### Role-Based Capabilities

| Capability | Employee | Supervisor |
| :--- | :---: | :---: |
| Query chatbot over all uploaded documents | ✅ | ✅ |
| View AI-generated citations & page excerpts | ✅ | ✅ |
| Create, view, and delete **own** chats | ✅ | ✅ |
| Access other users' conversations | ❌ | ❌ |
| Upload & ingest PDF documents | ❌ | ✅ |

> **Chat Isolation Protocol:** All chat sessions are strictly user-scoped (`chat_data["user_id"] == current_user["id"]`). Even Supervisors cannot view other employees' conversations.

### Firestore Data Schema

```text
/users/{user_id}
  ├── username: "Supervisor User"
  ├── email: "supervisor@company.com"
  ├── password: "$2b$12$...[BCrypt Hash]"
  ├── role: "Supervisor" | "Employee"
  ├── created_at: "2026-07-08T11:45:00Z"
  └── /token_usage/{YYYY-MM-DD}
        ├── date: "2026-12-31"
        ├── user_id: "{user_id}"
        ├── role: "Supervisor" | "Employee"
        ├── tokens_used: 1240
        ├── tokens_reserved: 0
        ├── input_tokens: 900
        ├── output_tokens: 340
        ├── requests_count: 3
        └── updated_at: "2026-12-31T11:45:30Z"

/chats/{chat_id}
  ├── user_id: "{user_id}"
  ├── username: "Supervisor User"
  ├── role: "Supervisor"
  ├── title: "Sick leave policy"
  ├── created_at: "2026-07-08T11:45:00Z"
  ├── updated_at: "2026-07-08T11:45:30Z"
  └── /messages/{message_id}
        ├── role: "user" | "assistant"
        ├── content: "..."
        ├── timestamp: "2026-07-08T11:45:10Z"
        └── sources: [{ source, page, score, content, preview }, ...]
```

### Per-User Daily Token Quotas & Rate Limiting

To prevent any single person—whether an **Employee** or a **Supervisor**—from monopolizing the shared LLM quota:

* **Isolated Daily Budget**: Every authenticated user receives an independent daily token cap (`USER_DAILY_TOKEN_LIMIT=50000` by default, resetting at UTC midnight; optionally customizable per role via `EMPLOYEE_DAILY_TOKEN_LIMIT` and `SUPERVISOR_DAILY_TOKEN_LIMIT`).
* **Transactional Pre-Flight Reservation**: `TokenQuotaManager` (`backend/token_limiter.py`) reserves an estimated token budget inside a Firestore transaction before invoking RAG (with a 120s TTL for crash recovery) and commits actual `input_tokens` + `output_tokens` in a `finally` block via `track_token_usage()` (`src/token_usage.py`).
* **HTTP `429` Enforcement & UI Meter**: Exhausted users receive `429 Too Many Requests` with `Retry-After`, `X-RateLimit-Limit`, and `X-RateLimit-Remaining` headers, while other users continue uninterrupted. The React sidebar displays each user's live **Daily Token Quota** via `GET /api/usage`.

---

## 6. NLP Pipeline Deep Dive

All custom NLP components are implemented in `src/nlp_utils.py`, `src/embeddings.py`, and `src/rag_architectures.py`:

1. **Query Intent Classification (`classify_query_intent` in `src/nlp_utils.py`)**
   * Detects simple greetings (`"hi"`, `"hello"`, `"thanks"`) and responds immediately without spending vector-store or LLM calls.
   * Detects comparative queries (`"compare"`, `"difference between"`, `"vs"`) and widens the hybrid retrieval pool (`candidate_k=20` instead of `15`) so both sides of a policy comparison are captured.
2. **Corpus-Aware Typo & Spell Correction (`BM25Index.correct_query` in `src/rag_architectures.py`)**
   * Fixes common short typos (`adn` → `and`, `teh` → `the`).
   * For unknown words `>= 4` characters, normalizes inflections and applies `difflib.get_close_matches(..., cutoff=0.74)` against the indexed handbook vocabulary (e.g., `"meals adn rest brakes"` → `"meals and rest break"`).
   * Passes the corrected query to **both** hybrid retrieval and the cross-encoder reranker.
3. **Lexical Normalization & HR Synonym Expansion (`nlp_tokenize`, `expand_query_with_synonyms` in `src/nlp_utils.py`)**
   * Strips English stopwords and applies light stemming (`ies` → `y`, `ing` → `""`, trailing `s`) so inflected forms match cleanly in BM25.
   * Expands HR acronyms and domain synonyms via `HR_SYNONYMS` (`pto` → `paid time off vacation leave`, `fmla` → `family medical leave act`, `ill` → `sick medical illness health`, `pay` → `salary compensation wage payroll`).
4. **Structure-Aware Chunking & Metadata Enrichment (`split_text_structure_aware`, `extract_policy_metadata` in `src/nlp_utils.py`)**
   * Splits PDFs along section and paragraph boundaries (`\n\n\n`, `\n\n`, `\n`, `. `, ` `) before character limits (`chunk_size=1000`, `chunk_overlap=200`).
   * Enriches every chunk with `policy_topic`, `policy_topics_csv` (e.g., `leave_and_pto`, `conduct_and_harassment`, `compensation_and_benefits`), and `has_duration_rule`.
5. **Calibrated Cross-Encoder Reranking (`CrossEncoderReranker.rerank` in `src/rag_architectures.py`)**
   * Scores `(clean_query, chunk)` pairs jointly using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
   * Calibrates raw MS MARCO logits via `prob = 1 / (1 + exp(-(logit + 4.0) / 2.0))` and blends unconditionally with dense cosine similarity: `final_score = 0.65 * prob + 0.35 * dense_score`.
   * Filters out chunks below `RAG_MIN_SCORE` (`0.25`) so out-of-scope queries return **0 citations** instead of noisy `0%` matches.
6. **Page-Level Citation Grouping (`format_sources_and_generate` in `src/rag_architectures.py`)**
   * Groups surviving chunks by `(source, page)`, keeps the highest match score per page, merges retrieved excerpts, and numbers them `[1]`, `[2]`, ... so inline LLM citations match the UI citation badges 1-to-1.

---

## 7. RAG Architectures Compared

All five architectures are implemented in the codebase and selectable via `RAG_MODE` in `.env`.

### Architecture 1: Basic RAG (`RAG_MODE="basic"`)
* **Code Placement**: `RAGRetriever.retrieve` in `src/search.py` + `AdvancedRAGPipeline.query` in `src/pipeline.py`
* **Strengths**: Simple, single-pass, handles paraphrased queries well.
* **Weaknesses**: Can miss exact policy terms, acronyms (`FMLA`, `401(k)`), or section numbers when dense embeddings dilute exact token matches.

```mermaid
flowchart LR
    Q["User Query"] --> EMB["EmbeddingManager (all-MiniLM-L6-v2)"]
    EMB --> VDB["ChromaDB Cosine Top-5 (min_score=0.25)"]
    VDB --> FMT["Format Context + Citations"]
    FMT --> LLM["GroqLLM (openai/gpt-oss-120b)"]
    LLM --> ANS["Answer + Citations"]
```

### Architecture 2: Vectorless RAG (`RAG_MODE="vectorless"`)
* **Code Placement**: `BM25Index` in `src/rag_architectures.py`
* **Strengths**: Exact keyword matching, zero embedding compute at query time.
* **Weaknesses**: Fails on paraphrased or conceptual questions that do not share exact vocabulary with the handbook.

```mermaid
flowchart LR
    Q["User Query"] --> TOK["nlp_tokenize + HR Synonyms + Fuzzy Typo Match"]
    TOK --> BM25["BM25Okapi Scoring (Top-5)"]
    BM25 --> GRP["Page-Level Citation Grouping"]
    GRP --> LLM["GroqLLM (openai/gpt-oss-120b)"]
    LLM --> ANS["Answer + Citations"]
```

### Architecture 3: Hybrid RAG (`RAG_MODE="hybrid"`)
* **Code Placement**: `hybrid_rrf_retrieve` in `src/rag_architectures.py`
* **Strengths**: Fastest overall (`0.822s` avg latency), combines semantic recall with exact keyword matching, highest citation accuracy (`0.900`).
* **Weaknesses**: RRF only uses rank positions, not deep query–passage interaction, so borderline chunks can enter top-5.

```mermaid
flowchart LR
    Q["User Query"] --> EXP["expand_query_with_synonyms"]
    EXP --> DENSE["Dense Cosine Top-15"]
    EXP --> SPARSE["BM25Okapi Top-15"]
    DENSE --> RRF["Reciprocal Rank Fusion (k=60, Top-5)"]
    SPARSE --> RRF
    RRF --> GRP["Page-Level Citation Grouping"]
    GRP --> LLM["GroqLLM (openai/gpt-oss-120b)"]
```

### Architecture 4: Hybrid + Re-ranker RAG (`RAG_MODE="hybrid_rerank"`) — Production Choice
* **Code Placement**: `BM25Index.correct_query`, `hybrid_rrf_retrieve`, `CrossEncoderReranker.rerank`, `format_sources_and_generate` in `src/rag_architectures.py` + `execute_rag` in `backend/main.py`
* **Strengths**: Highest **answer relevance (`0.870`)**, strong **correctness (`0.830`)**, filters out irrelevant chunks cleanly, single LLM call (`1.841s` avg latency), and lowest total token footprint.
* **Weaknesses**: Slightly slower than plain Hybrid (`+1.0s` for CPU cross-encoder inference).

```mermaid
flowchart LR
    Q["User Query"] --> INT["classify_query_intent"]
    INT -->|"greeting"| GR["Direct Greeting"]
    INT -->|"policy / comparative"| TYPO["BM25Index.correct_query"]
    TYPO --> EXP["expand_query_with_synonyms"]
    EXP --> DENSE["Dense Cosine Top-15/20"]
    EXP --> SPARSE["BM25Okapi Top-15/20"]
    DENSE --> RRF["Reciprocal Rank Fusion"]
    SPARSE --> RRF
    RRF --> RR["CrossEncoderReranker (min_score=0.25)"]
    RR --> GRP["Page-Level Grouping"]
    GRP --> LLM["GroqLLM (openai/gpt-oss-120b)"]
```

### Architecture 5: Agentic Hybrid RAG (`RAG_MODE="agentic_hybrid"`)
* **Code Placement**: `AgenticHybridRAG` (`StateGraph`) in `src/rag_architectures.py`
* **Strengths**: Highest **correctness (`0.933`)** and **faithfulness (`0.933`)**—self-corrects weak retrieval on complex multi-condition queries.
* **Weaknesses**: `12.0s` avg latency (6.5× slower than `hybrid_rerank_rag`) and consumes ~70% more tokens and 2–3× more LLM requests per query.

```mermaid
flowchart TD
    Q["User Query"] --> RET["retrieve (Hybrid RRF + CrossEncoder)"]
    RET --> GRADE["grade_documents (LLM Grader)"]
    GRADE -->|"REWRITE & attempts < 2"| REW["rewrite_query (LLM Optimizer)"]
    REW --> RET
    GRADE -->|"RELEVANT or max attempts"| GEN["generate (Page Grouping + GroqLLM)"]
    GEN --> ANS["Answer + Citations"]
```

---

## 8. LangSmith Evaluation & Multi-Model Experimentation

### Stage 1: Architecture Benchmark (`handbook_rag_eval`, 15 Examples)

All 5 architectures were evaluated on LangSmith using `openai/gpt-oss-120b` as the generator LLM:

| Architecture | Correctness | Faithfulness | Answer Relevance | Citation Accuracy | Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`basic_rag`** | `0.833` | `0.433`* | `0.857` | `0.867` | `7.177` |
| **`vectorless_rag`** | `0.767` | `0.500`* | `0.767` | `0.867` | `7.445` |
| **`hybrid_rag`** | `0.833` | `0.567`* | `0.827` | **`0.900`** | **`0.822`** |
| **`hybrid_rerank_rag`** | `0.830` | `0.633`* | **`0.870`** | `0.867` | `1.841` |
| **`agentic_hybrid_rag`** | **`0.933`** | **`0.933`** | `0.733` | `0.833` | `12.000` |

*\*The first four runs used `openai/gpt-oss-20b` as judge with `[:400]` chunk truncation on `faithfulness`; `agentic_hybrid_rag` used full chunk context with `qwen/qwen3.8-27b` as judge.*

#### Answer Quality & Feedback Metrics (`answer_relevance`, `citation_accuracy`, `correctness`, `faithfulness`)
![LangSmith Feedback Comparison](docs/comparison/langsmith_feedback_comparison.png)

#### System Latency (`P50` / `P99`) & Token Usage (`Input` / `Output`)
![LangSmith Latency and Tokens Comparison](docs/comparison/langsmith_latency_tokens_comparison.png)

### Why `hybrid_rerank_rag` Was Selected for Production
* **Best accuracy-to-latency & token-cost ratio**: Achieves the highest **answer relevance (`0.870`)** in **`1.84s`** with **1 LLM call** per query and the **lowest total token usage** (~21K tokens across the 15-question benchmark, vs. ~36K tokens and >30s P99 latency for `agentic_hybrid_rag`).
* **Zero-citation abstention**: Out-of-scope queries are filtered by `RAG_MIN_SCORE=0.25` before reaching the LLM.
* **Switchable anytime**: Setting `RAG_MODE="agentic_hybrid"` in `.env` switches to LangGraph multi-hop self-correction with zero code changes.

### Stage 2: Multi-Model LLM Experimentation (`handbook_rag_eval_LLM`, 15 Examples)

After locking **`hybrid_rerank_rag`** in Stage 1, we benchmarked four LLMs across Groq and Google Gemini on `handbook_rag_eval_LLM` (all evaluated by `gemini-3.5-flash-lite` as judge with full chunk context):

| Model | Provider | Correctness | Faithfulness | Answer Relevance | Citation Accuracy | Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openai/gpt-oss-120b`** | Groq | `0.920` | `0.967` | **`1.000`** | `0.867` | `1.822` |
| **`openai/gpt-oss-20b`** *(Selected)* | Groq | `0.933` | `0.967` | **`1.000`** | **`1.000`** | `2.416` |
| **`qwen/qwen3.8-27b`** | Groq | `0.900` | `0.967` | **`1.000`** | **`1.000`** | **`1.532`** |
| **`gemini-3.5-flash-lite`** | Google Gemini | **`0.940`** | **`1.000`** | `0.933` | `0.967` | `6.224` |

*(Note: `gemini-3.8-flash` was also tested, but its default reasoning latency averaged `~129s` per call, making it unsuitable for interactive chat compared to `gemini-3.5-flash-lite` at `6.224s`.)*

#### LLM Feedback & Latency Comparison (`P50` / `P99`)
![LangSmith LLM Feedback and Latency Comparison](docs/comparison/langsmith_llm_feedback_latency_comparison.png)

#### LLM Token Usage (`Input` / `Output`) & Error Rate
![LangSmith LLM Tokens and Error Rate Comparison](docs/comparison/langsmith_llm_tokens_error_comparison.png)

### Why We Chose `openai/gpt-oss-20b` Over Gemini and the Other Models

* **Versus `gemini-3.5-flash-lite` (`0.940` correctness, `1.000` faithfulness, `6.224s`)**: While Gemini scored `+0.007` higher on correctness and `+0.033` on faithfulness, it was **2.6× slower** (`6.224s` vs. `2.416s`) and scored lower on both **answer relevance** (`0.933` vs. `1.000`) and **citation accuracy** (`0.967` vs. `1.000`). For a real-time enterprise chat UI, `openai/gpt-oss-20b` delivers a much snappier user experience with perfect relevance and citation adherence.
* **Versus `openai/gpt-oss-120b` (`0.920` correctness, `0.867` citation accuracy, `1.822s`)**: `openai/gpt-oss-20b` actually **outperformed** the larger `120b` model on both **correctness** (`0.933` vs. `0.920`) and **citation accuracy** (`1.000` vs. `0.867`) while matching its `0.967` faithfulness and `1.000` answer relevance.
* **Versus `qwen/qwen3.8-27b` (`0.900` correctness, `1.532s`)**: `qwen/qwen3.8-27b` was the fastest (`1.532s`), but `openai/gpt-oss-20b` scored higher on **correctness** (`0.933` vs. `0.900`) while staying well under 2.5 seconds.
* **Reproducibility Commands**:
  ```powershell
  .\.venv\Scripts\python.exe scripts/evaluate_rag.py --dataset handbook_rag_eval_LLM --arch hybrid_rerank_rag --models openai/gpt-oss-120b openai/gpt-oss-20b qwen/qwen3.8-27b gemini-3.5-flash-lite --delay 6.0
  ```

### Stage 3: Hyperparameter Tuning (`hyperparameter tuning`, 15 Examples)

With **`hybrid_rerank_rag`** and **`openai/gpt-oss-20b`** selected, we performed a targeted 4-configuration hyperparameter sweep on the `hyperparameter tuning` dataset (judged by `gemini-3.5-flash-lite` with full chunk context, adding `context_precision` and `chunks_used` to measure retrieval signal-to-noise and context efficiency).

#### Hyperparameter Grid & Search Configurations

| Configuration | `RAG_TOP_K` (`top_k`) | `candidate_k` (RRF Pool) | `RAG_MIN_SCORE` (`min_score`) | `temperature` | Tuning Objective |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`baseline`** | `5` | `15` | `0.25` | `0.1` | Default starting configuration |
| **`high_recall`** | `6` | `25` | `0.20` | `0.1` | Maximize recall with wider candidate pool & lower threshold |
| **`strict_precision`** | `3` | `15` | `0.35` | `0.0` | Minimize noise & tokens with fewer, stricter chunks |
| **`balanced_det`** *(Winner)* | `5` | `20` | `0.30` | `0.0` | Wider RRF pool + stricter noise filter + deterministic output |

#### Hyperparameter Tuning Results Grid

| Config | Correctness | Faithfulness | Answer Relevance | Citation Accuracy | Context Precision | Chunks Used | Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** | `0.933` | **`0.967`** | `0.920` | **`1.000`** | `0.625` | `2.933` | `2.122` |
| **`high_recall`** | `0.933` | `0.933` | **`1.000`** | `0.900` | `0.533` | `3.400` | `3.714` |
| **`strict_precision`** | `0.900` | `0.887` | **`1.000`** | `0.900` | **`0.689`** | `1.933` | **`1.833`** |
| **`balanced_det` (Winner)** | **`0.953`** | **`0.967`** | **`1.000`** | `0.933` | `0.631` | `2.867` | `2.191` |

#### Hyperparameter Tuning Feedback & Latency Comparison (`P50` / `P99`)
![LangSmith Tuning Feedback and Latency Comparison](docs/comparison/langsmith_tuning_feedback_latency_comparison.png)

#### Hyperparameter Tuning Token Usage (`Input` / `Output`) & Error Rate
![LangSmith Tuning Tokens and Error Rate Comparison](docs/comparison/langsmith_tuning_tokens_error_comparison.png)

#### Why `balanced_det` Won
* **Higher `candidate_k` (`20`) + Stricter `min_score` (`0.30`)**: Feeding 20 RRF candidates to the Cross-Encoder while raising the cutoff from `0.25` to `0.30` filtered out borderline noise (`context_precision` improved from `0.625` → `0.631` with slightly fewer `chunks_used` at `2.867`).
* **Deterministic `temperature=0.0`**: Removed sampling variance, raising **correctness** (`0.933` → **`0.953`**) and **answer relevance** (`0.920` → **`1.000`**) at virtually identical latency (`2.191s` vs. `2.122s`).
* **Why `high_recall` & `strict_precision` Underperformed**: `high_recall` injected extra noisy chunks (`context_precision` dropped to `0.533`, latency jumped to `3.714s`, and token usage peaked at ~25K), while `strict_precision` pruned too aggressively (`1.933` chunks), dropping `correctness` to `0.900`.
* **Reproducibility Command**:
  ```powershell
  .\.venv\Scripts\python.exe scripts/tune_hyperparams.py
  ```

Live chat requests in `backend/main.py` are also traced in LangSmith via `@traceable` and `tracing_context` with `role`, `chat_id`, `user_id`, `agent_id`, and `environment` metadata.

---

## 9. Why LangChain + LangGraph

* **LangChain** provides the core building blocks: document loaders (`src/data_loader.py`), `RecursiveCharacterTextSplitter` (`src/nlp_utils.py`), and `ChatGroq` + message schemas (`src/pipeline.py`).
* Our production `hybrid_rerank_rag` pipeline is a **deterministic, single-pass DAG** (`intent → typo fix → hybrid retrieve → rerank → generate`), where LangGraph's cyclic state machine would add unnecessary latency and extra LLM calls.
* **LangGraph** (`StateGraph`) is used specifically where cyclic control flow is needed—inside `AgenticHybridRAG` (`src/rag_architectures.py`) for iterative `retrieve → grade_documents → rewrite_query` loops.

---

## 10. API Reference

| Method | Endpoint | Auth | Description |
| :---: | :--- | :---: | :--- |
| `GET` | `/health` | ❌ | Health check, vector count, active `rag_mode`, and models |
| `POST` | `/api/auth/register` | ❌ | Register a new `Employee` account |
| `POST` | `/api/auth/login` | ❌ | Authenticate and receive JWT token |
| `GET` | `/api/auth/me` | 🔐 | Get current user profile |
| `GET` | `/api/usage` | 🔐 | Get authenticated user's daily token usage and remaining quota |
| `GET` | `/api/chats` | 🔐 | List authenticated user's chats |
| `POST` | `/api/chats/create` | 🔐 | Create a new chat session |
| `GET` | `/api/chats/{id}` | 🔐 | Get messages for a chat (ownership verified) |
| `DELETE` | `/api/chats/{id}` | 🔐 | Delete a chat (ownership verified) |
| `POST` | `/api/chats/{id}/message` | 🔐 | Send query and receive cited `hybrid_rerank` RAG response |
| `POST` | `/api/documents/upload` | 🛡️ | Upload & ingest PDF (**Supervisor only**) |

---

## 11. Getting Started

### Prerequisites
* Python 3.12+, Node.js 18+
* Groq API Key ([console.groq.com](https://console.groq.com/))
* Firebase Project with `backend/serviceAccountKey.json`
* LangSmith API Key (optional, for tracing & evaluations)

### 1. Clone & Configure `.env`
```bash
git clone https://github.com/devachat/Enterprise-Knowledge-System.git
cd Enterprise-Knowledge-System
cp .env.example .env
```

Fill in your keys in `.env`:
```env
GROQ_API_KEY="your_groq_api_key"
JWT_SECRET="your_random_jwt_secret"
RAG_MODE="hybrid_rerank"
USER_DAILY_TOKEN_LIMIT="50000"
LANGSMITH_TRACING="true"
LANGSMITH_API_KEY="your_langsmith_api_key"
LANGSMITH_ENDPOINT="https://aws.api.smith.langchain.com"
LANGSMITH_PROJECT="queryforge"
LANGSMITH_AGENT_ID="queryforge"
LANGSMITH_AGENT_ENVIRONMENT="local"
```

### 2. Install Backend Dependencies & Seed Users
```bash
pip install -r requirements.txt
python backend/seed.py
```

Default seeded accounts:
* **Supervisor**: `supervisor@company.com` / `supervisor123` *(can upload PDFs + query)*
* **Employee**: `employee@company.com` / `employee123` *(can query all documents)*

### 3. Run Backend & Frontend
```bash
# Terminal 1: Backend (http://localhost:8000)
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Frontend (http://localhost:5173)
cd frontend
npm install
npm run dev
```

### 4. Run Tests & Frontend Checks
```bash
# Backend unit & FastAPI token-quota tests
python -m unittest -v tests/test_token_limiter.py

# Frontend lint & production build
cd frontend
npm run lint
npm run build
```

---

## 12. Future Deployment (Docker & Hugging Face Spaces)

A production **`Dockerfile`** is included in the repository root for future cloud deployment (exposing the FastAPI backend on port `7860` with writable `/app/data/vector_store` and `/tmp/huggingface` directories).

### Deploying the Backend on Hugging Face Spaces (Docker SDK)

1. **Create a Space**: Go to [huggingface.co/new-space](https://huggingface.co/new-space), choose **Docker → Blank** (requires a Hugging Face PRO plan for Docker Spaces, or use Railway / Google Cloud Run with the same `Dockerfile`).
2. **Push the Repository to the Space**:
   ```bash
   git remote add hf https://huggingface.co/spaces/<your-hf-username>/<space-name>
   git push hf main
   ```
   Hugging Face will automatically build the `Dockerfile` and start Uvicorn on port `7860`.
3. **Configure Secrets & Variables** in Space **Settings → Variables and secrets**:
   * **Secrets**: `GROQ_API_KEY`, `JWT_SECRET`, `FIREBASE_CREDENTIALS_JSON` *(single-line JSON from `backend/serviceAccountKey.json`)*, `LANGSMITH_API_KEY`
   * **Variables**: `RAG_MODE=hybrid_rerank`, `LLM_MODEL=openai/gpt-oss-20b`, `RAG_TOP_K=5`, `RAG_MIN_SCORE=0.30`, `ALLOWED_ORIGINS=https://<your-frontend-domain>`, `LANGSMITH_TRACING=true`, `LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com`
4. **Verify**: Open `https://<your-hf-username>-<space-name>.hf.space/health` and confirm `{"status": "ok"}`.

### Deploying the Frontend on Vercel

1. Import this GitHub repository in [vercel.com](https://vercel.com/) with **Root Directory** set to `frontend`.
2. Set `VITE_API_BASE_URL` to your deployed backend URL and deploy.
3. Add the resulting Vercel URL to `ALLOWED_ORIGINS` in your backend Space variables.
