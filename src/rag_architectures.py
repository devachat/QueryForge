"""Experimental and production RAG architectures:
1. Basic RAG (Dense Vector Search)
2. Vectorless RAG (NLP-tokenized BM25 Sparse Search)
3. Hybrid RAG (Dense + BM25 via Reciprocal Rank Fusion)
4. Hybrid + Re-ranker RAG (Hybrid RRF + CrossEncoder Reranking)
5. Agentic Hybrid RAG (LangGraph stateful retrieve -> grade -> rewrite loop)
"""

import difflib
import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langsmith import traceable
from sentence_transformers import CrossEncoder

from src.embeddings import EmbeddingManager
from src.nlp_utils import expand_query_with_synonyms, nlp_tokenize
from src.pipeline import GroqLLM, SYSTEM_PROMPT
from src.search import RAGRetriever
from src.vectorstore import VectorStore


class BM25Index:
    """In-memory BM25Okapi sparse retriever over ChromaDB documents with RBAC filtering."""

    def __init__(self, vector_store: VectorStore, k1: float = 1.5, b: float = 0.75):
        self.vector_store = vector_store
        self.k1 = k1
        self.b = b
        self.docs: List[Dict[str, Any]] = []
        self.doc_freqs: Counter = Counter()
        self.doc_lens: List[int] = []
        self.avg_dl: float = 0.0
        self.tokenized_docs: List[Counter] = []
        self.refresh()

    def refresh(self) -> None:
        raw = self.vector_store.collection.get(include=["documents", "metadatas"])
        ids = raw.get("ids") or []
        documents = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []

        self.docs = []
        self.doc_freqs = Counter()
        self.doc_lens = []
        self.tokenized_docs = []

        for doc_id, content, meta in zip(ids, documents, metadatas):
            tokens = nlp_tokenize(content or "")
            tf = Counter(tokens)
            self.docs.append({"id": doc_id, "content": content, "metadata": meta or {}})
            self.tokenized_docs.append(tf)
            self.doc_lens.append(len(tokens))
            for term in tf:
                self.doc_freqs[term] += 1

        self.avg_dl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0

    def correct_query(self, query: str) -> str:
        """Correct misspelled words in the query using the indexed corpus vocabulary."""
        if not self.doc_freqs:
            return query

        common_typos = {"adn": "and", "nad": "and", "teh": "the", "hte": "the"}

        def _replace(match: re.Match) -> str:
            word = match.group(0)
            low = word.lower()
            if low in common_typos:
                return common_typos[low]
            if len(low) < 4 or low in self.doc_freqs:
                return word
            norm = nlp_tokenize(low)
            target = norm[0] if norm else low
            if target in self.doc_freqs:
                return word
            matches = difflib.get_close_matches(target, self.doc_freqs.keys(), n=1, cutoff=0.74)
            return matches[0] if matches else word

        return re.sub(r"[A-Za-z]{3,}", _replace, query)

    @traceable(run_type="retriever", name="bm25_vectorless_retrieve")
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if not self.docs:
            return []

        q_tokens = nlp_tokenize(query, expand_synonyms=True)
        if not q_tokens:
            return []

        q_tokens = [
            (difflib.get_close_matches(t, self.doc_freqs.keys(), n=1, cutoff=0.78)[0] if t not in self.doc_freqs and len(t) >= 4 and difflib.get_close_matches(t, self.doc_freqs.keys(), n=1, cutoff=0.78) else t)
            for t in q_tokens
        ]

        n_docs = len(self.docs)
        scored: List[tuple[float, int]] = []

        for idx, (doc, tf, dl) in enumerate(zip(self.docs, self.tokenized_docs, self.doc_lens)):
            if where:
                meta = doc["metadata"]
                if any(meta.get(k) != v for k, v in where.items()):
                    continue

            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self.doc_freqs.get(term, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)

            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]
        max_score = top[0][0] if top else 1.0

        results: List[Dict[str, Any]] = []
        for rank, (raw_score, idx) in enumerate(top, start=1):
            doc = self.docs[idx]
            results.append({
                "id": doc["id"],
                "content": doc["content"],
                "metadata": doc["metadata"],
                "similarity_score": round(raw_score / max_score, 4) if max_score > 0 else 0.0,
                "bm25_score": round(raw_score, 4),
                "rank": rank,
            })
        return results


class CrossEncoderReranker:
    """Cross-encoder reranker for precision re-scoring of hybrid retrieval candidates."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        try:
            self.model = CrossEncoder(model_name)
        except Exception:
            self.model = CrossEncoder(model_name, local_files_only=True)

    @traceable(run_type="retriever", name="cross_encoder_rerank")
    def rerank(
        self,
        query: str,
        docs: List[Dict[str, Any]],
        top_k: int = 5,
        min_score: float = 0.25,
    ) -> List[Dict[str, Any]]:
        if not docs:
            return []
        pairs = [(query, d["content"]) for d in docs]
        logits = self.model.predict(pairs)
        reranked: List[Dict[str, Any]] = []
        for doc, logit in zip(docs, logits):
            # MS MARCO cross-encoder logits are centered around -4 for borderline relevance
            # and -10+ for unrelated text; blend with dense cosine similarity so short/typo
            # queries with strong semantic overlap are preserved while out-of-scope stays < 0.25.
            prob = 1.0 / (1.0 + math.exp(-(float(logit) + 4.0) / 2.0))
            dense_score = float(doc.get("dense_score", 0.0))
            blended = 0.65 * prob + 0.35 * dense_score
            if blended < min_score:
                continue
            updated = dict(doc)
            updated["rerank_score"] = round(blended, 4)
            updated["similarity_score"] = round(blended, 4)
            reranked.append(updated)

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        for rank, d in enumerate(reranked[:top_k], start=1):
            d["rank"] = rank
        return reranked[:top_k]


@traceable(run_type="retriever", name="hybrid_rrf_retrieve")
def hybrid_rrf_retrieve(
    query: str,
    dense_retriever: RAGRetriever,
    bm25_index: BM25Index,
    top_k: int = 5,
    candidate_k: int = 15,
    rrf_k: int = 60,
    where: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Fuse dense cosine results and sparse BM25 results using Reciprocal Rank Fusion."""
    expanded_query = expand_query_with_synonyms(query)
    dense_docs = dense_retriever.retrieve(expanded_query, top_k=candidate_k, score_threshold=0.0, where=where)
    sparse_docs = bm25_index.retrieve(expanded_query, top_k=candidate_k, where=where)

    fused: Dict[str, Dict[str, Any]] = {}
    rrf_scores: Dict[str, float] = {}

    for rank, doc in enumerate(dense_docs, start=1):
        doc_id = doc["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))
        item = dict(doc)
        item["dense_score"] = float(doc.get("similarity_score", 0.0))
        fused[doc_id] = item

    for rank, doc in enumerate(sparse_docs, start=1):
        doc_id = doc["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))
        if doc_id not in fused:
            fused[doc_id] = dict(doc)

    ranked_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]
    max_rrf = rrf_scores[ranked_ids[0]] if ranked_ids else 1.0

    results: List[Dict[str, Any]] = []
    for rank, doc_id in enumerate(ranked_ids, start=1):
        item = fused[doc_id]
        item["rrf_score"] = round(rrf_scores[doc_id], 6)
        item["similarity_score"] = round(rrf_scores[doc_id] / max_rrf, 4) if max_rrf > 0 else 0.0
        item["rank"] = rank
        results.append(item)
    return results


def format_sources_and_generate(
    results: List[Dict[str, Any]],
    question: str,
    llm: GroqLLM,
) -> Dict[str, Any]:
    """Shared context formatter, LLM call, and source citation builder."""
    if not results:
        return {
            "question": question,
            "answer": "I could not find relevant information for that question in the available policy documents.",
            "sources": [],
        }

    # Group chunks by (source_name, page) so each referenced page produces one citation
    grouped: Dict[tuple[str, Any], Dict[str, Any]] = {}
    for doc in results:
        meta = doc.get("metadata") or {}
        source_name = meta.get("source_file") or os.path.splitext(
            os.path.basename(str(meta.get("source", "unknown")))
        )[0]
        page = meta.get("page", "unknown")
        content = doc["content"]
        score = float(doc.get("similarity_score", 0.0))
        key = (source_name, page)

        if key not in grouped:
            grouped[key] = {
                "source": source_name,
                "page": page,
                "score": score,
                "chunks": [content],
            }
        else:
            grouped[key]["score"] = max(grouped[key]["score"], score)
            if content not in grouped[key]["chunks"]:
                grouped[key]["chunks"].append(content)

    context_blocks: List[str] = []
    sources: List[Dict[str, Any]] = []
    for idx, entry in enumerate(grouped.values(), start=1):
        combined_content = "\n\n...\n\n".join(entry["chunks"])
        context_blocks.append(f"[{idx}] (Source: {entry['source']}, Page: {entry['page']})\n{combined_content}")
        sources.append({
            "source": entry["source"],
            "page": entry["page"],
            "score": entry["score"],
            "content": combined_content,
            "preview": combined_content[:300] + ("..." if len(combined_content) > 300 else ""),
        })

    context = "\n\n---\n\n".join(context_blocks)
    answer = llm.generate_response(query=question, context=context)
    return {"question": question, "answer": answer, "sources": sources}


class AgenticState(TypedDict):
    question: str
    rewritten_query: str
    where: Optional[Dict[str, Any]]
    documents: List[Dict[str, Any]]
    grade: str
    attempts: int
    answer: str
    sources: List[Dict[str, Any]]


class AgenticHybridRAG:
    """LangGraph-orchestrated Agentic Hybrid RAG with retrieval grading and query rewriting."""

    def __init__(
        self,
        dense_retriever: RAGRetriever,
        bm25_index: BM25Index,
        llm: GroqLLM,
        reranker: Optional[CrossEncoderReranker] = None,
        top_k: int = 5,
        max_attempts: int = 2,
    ):
        self.dense_retriever = dense_retriever
        self.bm25_index = bm25_index
        self.llm = llm
        self.reranker = reranker
        self.top_k = top_k
        self.max_attempts = max_attempts
        self.graph = self._build_graph()

    def _retrieve_node(self, state: AgenticState) -> Dict[str, Any]:
        query = state["rewritten_query"] or state["question"]
        candidates = hybrid_rrf_retrieve(
            query=query,
            dense_retriever=self.dense_retriever,
            bm25_index=self.bm25_index,
            top_k=15 if self.reranker else self.top_k,
            candidate_k=15,
            where=state.get("where"),
        )
        if self.reranker and candidates:
            candidates = self.reranker.rerank(query, candidates, top_k=self.top_k, min_score=0.25)
        return {"documents": candidates, "attempts": state["attempts"] + 1}

    def _grade_node(self, state: AgenticState) -> Dict[str, Any]:
        docs = state["documents"]
        if not docs:
            return {"grade": "insufficient"}

        snippets = "\n\n".join(
            f"[{i+1}] {d['content'][:350]}" for i, d in enumerate(docs[:3])
        )
        prompt = (
            f"Question: {state['question']}\n\n"
            f"Top Retrieved Excerpts:\n{snippets}\n\n"
            "Do these excerpts contain enough relevant policy information to answer the question, "
            "or is the question clearly out-of-scope of an employee handbook?\n"
            "Reply with ONLY one word: RELEVANT or REWRITE."
        )
        resp = self.llm.invoke_messages([
            SystemMessage(content="You are a strict retrieval relevance grader."),
            HumanMessage(content=prompt),
        ])
        verdict = resp.content.strip().upper()
        return {"grade": "rewrite" if "REWRITE" in verdict else "relevant"}

    def _rewrite_node(self, state: AgenticState) -> Dict[str, Any]:
        prompt = (
            f"Original question: {state['question']}\n"
            f"Previous search query: {state['rewritten_query']}\n\n"
            "Rewrite the search query using formal HR / employee handbook terminology "
            "and keywords to improve document retrieval. Return ONLY the rewritten query."
        )
        resp = self.llm.invoke_messages([
            SystemMessage(content="You optimize search queries for HR policy retrieval."),
            HumanMessage(content=prompt),
        ])
        return {"rewritten_query": resp.content.strip()}

    def _generate_node(self, state: AgenticState) -> Dict[str, Any]:
        res = format_sources_and_generate(state["documents"], state["question"], self.llm)
        return {"answer": res["answer"], "sources": res["sources"]}

    def _route_after_grade(self, state: AgenticState) -> str:
        if state["grade"] == "rewrite" and state["attempts"] < self.max_attempts:
            return "rewrite_query"
        return "generate"

    def _build_graph(self):
        builder = StateGraph(AgenticState)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("grade_documents", self._grade_node)
        builder.add_node("rewrite_query", self._rewrite_node)
        builder.add_node("generate", self._generate_node)

        builder.set_entry_point("retrieve")
        builder.add_edge("retrieve", "grade_documents")
        builder.add_conditional_edges(
            "grade_documents",
            self._route_after_grade,
            {"rewrite_query": "rewrite_query", "generate": "generate"},
        )
        builder.add_edge("rewrite_query", "retrieve")
        builder.add_edge("generate", END)
        return builder.compile()

    @traceable(run_type="chain", name="agentic_hybrid_rag_query")
    def query(self, question: str, where: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        initial: AgenticState = {
            "question": question,
            "rewritten_query": question,
            "where": where,
            "documents": [],
            "grade": "",
            "attempts": 0,
            "answer": "",
            "sources": [],
        }
        final_state = self.graph.invoke(initial)
        return {
            "question": question,
            "answer": final_state["answer"],
            "sources": final_state["sources"],
            "attempts": final_state["attempts"],
        }
