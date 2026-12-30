"""LangSmith experimental benchmark comparing 5 RAG architectures:
1. basic_rag (Dense Cosine)
2. vectorless_rag (NLP-tokenized BM25)
3. hybrid_rag (Dense + BM25 RRF)
4. hybrid_rerank_rag (Dense + BM25 RRF + CrossEncoder Reranker)
5. agentic_hybrid_rag (LangGraph stateful retrieve -> grade -> rewrite -> generate)
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langsmith import Client, evaluate, traceable

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from src.embeddings import EmbeddingManager  # noqa: E402
from src.pipeline import AdvancedRAGPipeline, GroqLLM, SYSTEM_PROMPT  # noqa: E402
from src.rag_architectures import (  # noqa: E402
    AgenticHybridRAG,
    BM25Index,
    CrossEncoderReranker,
    format_sources_and_generate,
    hybrid_rrf_retrieve,
)
from src.search import RAGRetriever  # noqa: E402
from src.vectorstore import VectorStore  # noqa: E402

DATASET_NAME = os.getenv("LANGSMITH_DATASET", "handbook_rag_eval")


def ensure_dataset(client: Client, dataset_name: str) -> str:
    existing = list(client.list_datasets(dataset_name=dataset_name))
    if existing:
        return existing[0].name
    raise RuntimeError(f"LangSmith dataset '{dataset_name}' was not found.")


def _with_retry(fn, max_retries: int = 4, base_delay: float = 8.0):
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            if ("429" in str(exc) or "rate_limit" in str(exc).lower()) and attempt < max_retries - 1:
                wait = base_delay * (attempt + 1)
                print(f"Rate limit hit; sleeping {wait:.0f}s before retry {attempt + 1}/{max_retries - 1}...")
                time.sleep(wait)
                continue
            raise


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


class GeminiLLM:
    """Adapter matching GroqLLM.generate_response for Google Gemini models."""

    def __init__(self, model_name: str = "gemini-3.8-flash", api_key: str | None = None):
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.model_name = model_name
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for Gemini evaluation.")
        self.llm = ChatGoogleGenerativeAI(model=model_name, google_api_key=self.api_key)

    @traceable(run_type="chain", name="gemini_generate_response")
    def generate_response(self, query: str, context: str) -> str:
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=(
                "Context:\n{context}\n\n"
                "Question: {question}\n\n"
                "Answer concisely with inline citations (e.g. [1]):"
            ),
        ).format(context=context, question=query)
        resp = self.llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)])
        return _extract_text(resp.content)


def build_llm(model_name: str):
    if model_name.startswith("gemini"):
        return GeminiLLM(model_name=model_name)
    return GroqLLM(model_name=model_name, api_key=os.getenv("GROQ_API_KEY"))


def _judge_score(judge_llm: Any, prompt: str) -> tuple[float, str]:
    resp = _with_retry(
        lambda: judge_llm.invoke([
            SystemMessage(
                content=(
                    "You are an impartial evaluation judge. Return ONLY valid JSON with keys "
                    "'score' (float between 0.0 and 1.0) and 'reason' (short 1-sentence string)."
                )
            ),
            HumanMessage(content=prompt),
        ])
    )
    text = _extract_text(resp.content).strip()
    if "```" in text:
        text = text.split("```")[1].replace("json", "", 1).strip()
    try:
        parsed = json.loads(text)
        score = max(0.0, min(1.0, float(parsed.get("score", 0.0))))
        reason = str(parsed.get("reason", ""))
        return score, reason
    except Exception:
        return 0.5, f"Unparsed judge output: {text[:120]}"


def main() -> None:
    all_architectures = [
        "basic_rag",
        "vectorless_rag",
        "hybrid_rag",
        "hybrid_rerank_rag",
        "agentic_hybrid_rag",
    ]
    parser = argparse.ArgumentParser(description="Run LangSmith RAG evaluation across architectures.")
    parser.add_argument(
        "--arch",
        nargs="+",
        choices=all_architectures,
        default=all_architectures,
        help="Architectures to evaluate (default: all 5).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Generator LLMs to evaluate (e.g. openai/gpt-oss-120b openai/gpt-oss-20b qwen/qwen3.8-27b gemini-3.8-flash).",
    )
    parser.add_argument(
        "--dataset",
        default=DATASET_NAME,
        help="LangSmith dataset name to evaluate against.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=12.0,
        help="Seconds to pause between examples to stay under rate limits (default: 12.0).",
    )
    args = parser.parse_args()

    client = Client()
    dataset_name = ensure_dataset(client, args.dataset)
    print(f"Using LangSmith dataset: {dataset_name}")

    embedding_manager = EmbeddingManager(model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    vector_store = VectorStore(
        collection_name=os.getenv("CHROMA_COLLECTION_NAME", "pdf_documents"),
        persist_directory=os.getenv("VECTOR_STORE_PATH", os.path.join(PROJECT_ROOT, "data", "vector_store")),
    )
    dense_retriever = RAGRetriever(vector_store=vector_store, embedding_manager=embedding_manager)
    bm25_index = BM25Index(vector_store=vector_store)
    reranker = CrossEncoderReranker(model_name=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))

    model_list = args.models or [os.getenv("LLM_MODEL", "openai/gpt-oss-120b")]
    judge_model_name = os.getenv("JUDGE_LLM_MODEL", "gemini-3.5-flash-lite")
    if judge_model_name.startswith("gemini"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        judge_llm = ChatGoogleGenerativeAI(
            model=judge_model_name,
            google_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        )
    else:
        judge_llm = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name=judge_model_name,
            temperature=0.0,
            max_tokens=256,
        )

    def _run_arch(arch_name: str, gen_llm: Any, inputs: Dict[str, Any]) -> Dict[str, Any]:
        q = inputs["question"]
        where = None
        t0 = time.perf_counter()

        def _invoke():
            if arch_name == "basic_rag":
                return AdvancedRAGPipeline(retriever=dense_retriever, llm=gen_llm).query(q, top_k=5, min_score=0.25, where=where)
            if arch_name == "vectorless_rag":
                docs = bm25_index.retrieve(q, top_k=5, where=where)
                return format_sources_and_generate(docs, q, gen_llm)
            if arch_name == "hybrid_rag":
                docs = hybrid_rrf_retrieve(q, dense_retriever, bm25_index, top_k=5, where=where)
                return format_sources_and_generate(docs, q, gen_llm)
            if arch_name == "hybrid_rerank_rag":
                cq = bm25_index.correct_query(q)
                cands = hybrid_rrf_retrieve(cq, dense_retriever, bm25_index, top_k=15, candidate_k=15, where=where)
                docs = reranker.rerank(cq, cands, top_k=5, min_score=0.25)
                return format_sources_and_generate(docs, q, gen_llm)
            if arch_name == "agentic_hybrid_rag":
                return AgenticHybridRAG(
                    dense_retriever=dense_retriever,
                    bm25_index=bm25_index,
                    llm=gen_llm,
                    reranker=reranker,
                    top_k=5,
                ).query(q, where=where)
            raise ValueError(arch_name)

        res = _with_retry(_invoke)
        latency = round(time.perf_counter() - t0, 3)
        if args.delay > 0:
            time.sleep(args.delay)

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

    # Evaluators
    def correctness(inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> Dict[str, Any]:
        answer = outputs.get("answer", "")
        if not answer:
            return {"key": "correctness", "score": 0.0, "comment": "Empty or errored output"}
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
            return {"key": "faithfulness", "score": 0.0, "comment": "Empty or errored output"}
        context = outputs.get("context", "")
        if not context:
            abstained = any(
                phrase in answer.lower()
                for phrase in ("could not find", "not found", "no information", "does not specify", "available policy documents")
            )
            return {"key": "faithfulness", "score": 1.0 if abstained else 0.0, "comment": "No-context abstention check"}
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
            return {"key": "answer_relevance", "score": 0.0, "comment": "Empty or errored output"}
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
                phrase in answer.lower()
                for phrase in ("could not find", "not found", "does not specify", "not mention", "available policy documents")
            )
            return {"key": "citation_accuracy", "score": 1.0 if abstained else 0.0, "comment": "Abstention check"}
        has_sources = len(outputs.get("sources", [])) > 0
        has_inline_cite = "[1]" in answer or "[2]" in answer
        score = 1.0 if (has_sources and has_inline_cite) else (0.5 if has_sources else 0.0)
        return {"key": "citation_accuracy", "score": score, "comment": f"sources={len(outputs.get('sources', []))}, inline={has_inline_cite}"}

    def latency_metric(outputs: Dict[str, Any]) -> Dict[str, Any]:
        return {"key": "latency_seconds", "score": outputs.get("latency_seconds", 0.0)}

    architectures = args.arch

    summary: List[Dict[str, Any]] = []
    for model_name in model_list:
        gen_llm = build_llm(model_name)
        short_model = model_name.split("/")[-1]
        for arch in architectures:
            print(f"\n=== Running LangSmith Experiment: {arch} | model={model_name} ===")
            exp_results = evaluate(
                lambda inp, a=arch, g=gen_llm: _run_arch(a, g, inp),
                data=dataset_name,
                evaluators=[correctness, faithfulness, answer_relevance, citation_check, latency_metric],
                experiment_prefix=f"eks-{arch}-{short_model}",
                max_concurrency=1,
                metadata={"architecture": arch, "llm": model_name, "judge_llm": judge_model_name},
            )

            scores_by_key: Dict[str, List[float]] = {}
            for row in exp_results:
                eval_res = row.get("evaluation_results", {}).get("results", [])
                for r in eval_res:
                    if r.score is not None:
                        scores_by_key.setdefault(r.key, []).append(float(r.score))

            row_summary: Dict[str, Any] = {"architecture": arch, "model": model_name}
            for k, vals in scores_by_key.items():
                row_summary[k] = round(sum(vals) / len(vals), 3) if vals else 0.0
            summary.append(row_summary)
            print(f"Summary for {arch} ({model_name}): {row_summary}")

    out_path = os.path.join(PROJECT_ROOT, "scripts", "eval_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full comparison to {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
