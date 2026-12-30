"""Targeted hyperparameter tuning for hybrid_rerank_rag + openai/gpt-oss-20b
on the LangSmith 'hyperparameter tuning' dataset.
"""

import json
import os
import sys
import time
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import Client, evaluate

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from scripts.evaluate_rag import _judge_score, _with_retry  # noqa: E402
from src.embeddings import EmbeddingManager  # noqa: E402
from src.pipeline import GroqLLM  # noqa: E402
from src.rag_architectures import (  # noqa: E402
    BM25Index,
    CrossEncoderReranker,
    format_sources_and_generate,
    hybrid_rrf_retrieve,
)
from src.search import RAGRetriever  # noqa: E402
from src.vectorstore import VectorStore  # noqa: E402

DATASET_NAME = "hyperparameter tuning"
GEN_MODEL = "openai/gpt-oss-20b"
JUDGE_MODEL = os.getenv("JUDGE_LLM_MODEL", "gemini-3.5-flash-lite")

CONFIGS: List[Dict[str, Any]] = [
    {"name": "baseline", "top_k": 5, "candidate_k": 15, "min_score": 0.25, "temperature": 0.1},
    {"name": "high_recall", "top_k": 6, "candidate_k": 25, "min_score": 0.20, "temperature": 0.1},
    {"name": "strict_precision", "top_k": 3, "candidate_k": 15, "min_score": 0.35, "temperature": 0.0},
    {"name": "balanced_det", "top_k": 5, "candidate_k": 20, "min_score": 0.30, "temperature": 0.0},
]


def main() -> None:
    client = Client()
    ds = list(client.list_datasets(dataset_name=DATASET_NAME))
    if not ds:
        raise RuntimeError(f"LangSmith dataset '{DATASET_NAME}' not found.")
    print(f"Using LangSmith dataset: {DATASET_NAME} (id={ds[0].id})")

    embedding_manager = EmbeddingManager(model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    vector_store = VectorStore(
        collection_name=os.getenv("CHROMA_COLLECTION_NAME", "pdf_documents"),
        persist_directory=os.getenv("VECTOR_STORE_PATH", os.path.join(PROJECT_ROOT, "data", "vector_store")),
    )
    dense_retriever = RAGRetriever(vector_store=vector_store, embedding_manager=embedding_manager)
    bm25_index = BM25Index(vector_store=vector_store)
    reranker = CrossEncoderReranker(model_name=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))

    judge_llm = ChatGoogleGenerativeAI(
        model=JUDGE_MODEL,
        google_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
    )

    def correctness(inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> Dict[str, Any]:
        answer = outputs.get("answer", "")
        if not answer:
            return {"key": "correctness", "score": 0.0, "comment": "Empty output"}
        expected = reference_outputs.get("reference_answer") or reference_outputs.get("expected_answer", "")
        score, reason = _judge_score(
            judge_llm,
            f"Question: {inputs['question']}\n"
            f"Reference Answer: {expected}\n"
            f"Model Answer: {answer}\n\n"
            "Score how accurately and completely the Model Answer matches the facts in the Reference Answer (0.0-1.0).",
        )
        return {"key": "correctness", "score": score, "comment": reason}

    def faithfulness(inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> Dict[str, Any]:
        answer = outputs.get("answer", "")
        if not answer:
            return {"key": "faithfulness", "score": 0.0, "comment": "Empty output"}
        context = outputs.get("context", "")
        if not context:
            abstained = any(
                p in answer.lower()
                for p in ("could not find", "not found", "no information", "does not specify", "available policy documents")
            )
            return {"key": "faithfulness", "score": 1.0 if abstained else 0.0, "comment": "Abstention check"}
        score, reason = _judge_score(
            judge_llm,
            f"Retrieved Context:\n{context}\n\n"
            f"Model Answer:\n{answer}\n\n"
            "Score whether EVERY factual claim in the Model Answer is grounded in the Retrieved Context without hallucination (0.0-1.0).",
        )
        return {"key": "faithfulness", "score": score, "comment": reason}

    def answer_relevance(inputs: Dict[str, Any], outputs: Dict[str, Any]) -> Dict[str, Any]:
        answer = outputs.get("answer", "")
        if not answer:
            return {"key": "answer_relevance", "score": 0.0, "comment": "Empty output"}
        score, reason = _judge_score(
            judge_llm,
            f"Question: {inputs['question']}\n"
            f"Model Answer: {answer}\n\n"
            "Score how directly and clearly the Model Answer addresses the Question (0.0-1.0).",
        )
        return {"key": "answer_relevance", "score": score, "comment": reason}

    def citation_check(outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> Dict[str, Any]:
        answer = outputs.get("answer", "")
        expected = (reference_outputs.get("reference_answer") or "").lower()
        if "does not specify" in expected or "not mentioned" in expected:
            abstained = any(
                p in answer.lower()
                for p in ("could not find", "not found", "does not specify", "not mention", "available policy documents")
            )
            return {"key": "citation_accuracy", "score": 1.0 if abstained else 0.0, "comment": "Abstention check"}
        has_sources = len(outputs.get("sources", [])) > 0
        has_inline_cite = "[1]" in answer or "[2]" in answer
        score = 1.0 if (has_sources and has_inline_cite) else (0.5 if has_sources else 0.0)
        return {"key": "citation_accuracy", "score": score, "comment": f"sources={len(outputs.get('sources', []))}, inline={has_inline_cite}"}

    def latency_metric(outputs: Dict[str, Any]) -> Dict[str, Any]:
        return {"key": "latency_seconds", "score": outputs.get("latency_seconds", 0.0)}

    def chunks_used(outputs: Dict[str, Any]) -> Dict[str, Any]:
        return {"key": "chunks_used", "score": float(len(outputs.get("sources", [])))}

    def context_precision(inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> Dict[str, Any]:
        sources = outputs.get("sources", [])
        expected = (reference_outputs.get("reference_answer") or "").lower()
        if "does not specify" in expected or "not mentioned" in expected:
            return {"key": "context_precision", "score": 1.0 if len(sources) == 0 else 0.0, "comment": f"Out-of-scope chunks={len(sources)}"}
        if not sources:
            return {"key": "context_precision", "score": 0.0, "comment": "No sources retrieved"}
        context = outputs.get("context", "")
        score, reason = _judge_score(
            judge_llm,
            f"Question: {inputs['question']}\n\n"
            f"Retrieved Context Chunks:\n{context}\n\n"
            "Score what fraction of the retrieved chunks are actually relevant and useful for answering the Question (0.0-1.0).",
        )
        return {"key": "context_precision", "score": score, "comment": reason}

    summary: List[Dict[str, Any]] = []
    for cfg in CONFIGS:
        gen_llm = GroqLLM(
            model_name=GEN_MODEL,
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=cfg["temperature"],
        )

        def _run_cfg(inputs: Dict[str, Any], c=cfg, g=gen_llm) -> Dict[str, Any]:
            q = inputs["question"]
            t0 = time.perf_counter()

            def _invoke():
                cq = bm25_index.correct_query(q)
                cands = hybrid_rrf_retrieve(
                    cq,
                    dense_retriever,
                    bm25_index,
                    top_k=c["candidate_k"],
                    candidate_k=c["candidate_k"],
                )
                docs = reranker.rerank(cq, cands, top_k=c["top_k"], min_score=c["min_score"])
                return format_sources_and_generate(docs, q, g)

            res = _with_retry(_invoke)
            latency = round(time.perf_counter() - t0, 3)
            time.sleep(6.0)

            sources = res.get("sources", [])
            context_text = "\n\n".join(
                f"[{i+1}] ({s['source']} p.{s['page']}): {s['content']}"
                for i, s in enumerate(sources)
            )
            return {
                "answer": res["answer"],
                "sources": sources,
                "context": context_text,
                "latency_seconds": latency,
            }

        print(f"\n=== Tuning Config: {cfg['name']} {cfg} ===")
        exp_results = evaluate(
            _run_cfg,
            data=DATASET_NAME,
            evaluators=[correctness, faithfulness, answer_relevance, citation_check, context_precision, chunks_used, latency_metric],
            experiment_prefix=f"tune-{cfg['name']}",
            max_concurrency=1,
            metadata={"architecture": "hybrid_rerank_rag", "llm": GEN_MODEL, **cfg},
        )

        scores_by_key: Dict[str, List[float]] = {}
        for row in exp_results:
            eval_res = row.get("evaluation_results", {}).get("results", [])
            for r in eval_res:
                if r.score is not None:
                    scores_by_key.setdefault(r.key, []).append(float(r.score))

        row_summary: Dict[str, Any] = dict(cfg)
        for k, vals in scores_by_key.items():
            row_summary[k] = round(sum(vals) / len(vals), 3) if vals else 0.0
        summary.append(row_summary)
        print(f"Summary for {cfg['name']}: {row_summary}")

    out_path = os.path.join(PROJECT_ROOT, "scripts", "tuning_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved tuning comparison to {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
