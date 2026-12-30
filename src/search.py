from typing import List, Dict, Any, Optional
from langsmith import traceable
from src.vectorstore import VectorStore
from src.embeddings import EmbeddingManager

class RAGRetriever:
    """Handles query-based retrieval from the vector store"""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        """
        Initialize the retriever

        Args:
            vector_store: Vector store containing document embeddings
            embedding_manager: Manager for generating query embeddings
        """
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    @traceable(run_type="retriever", name="chroma_dense_retrieve")
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query

        Args:
            query: The search query
            top_k: Number of top results to return
            score_threshold: Minimum similarity score threshold (0.0 to 1.0)
            where: Optional ChromaDB metadata filter (e.g. topic or source filter)

        Returns:
            List of retrieved documents
        """
        total_docs = self.vector_store.collection.count()
        if total_docs == 0:
            print("Vector store collection is empty.")
            return []

        n_results = min(max(1, top_k), total_docs)
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]
        space = (self.vector_store.collection.metadata or {}).get("hnsw:space", "l2")

        try:
            query_kwargs: Dict[str, Any] = {
                "query_embeddings": [query_embedding.tolist()],
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                query_kwargs["where"] = where

            results = self.vector_store.collection.query(**query_kwargs)

            retrieved_docs = []

            if results["documents"] and results["documents"][0]:
                documents = results["documents"][0]
                metadatas = results["metadatas"][0]
                distances = results["distances"][0]
                ids = results["ids"][0]

                for i, (doc_id, document, metadata, distance) in enumerate(
                    zip(ids, documents, metadatas, distances)
                ):
                    if space == "cosine":
                        similarity_score = 1.0 - float(distance)
                    elif space == "ip":
                        similarity_score = float(1.0 - distance)
                    else:
                        # L2 squared distance for unit-normalized vectors: d^2 = 2 - 2*cos(theta)
                        similarity_score = 1.0 - (float(distance) / 2.0)

                    similarity_score = max(0.0, min(1.0, similarity_score))

                    if score_threshold <= 0.0 or similarity_score >= score_threshold:
                        retrieved_docs.append({
                            "id": doc_id,
                            "content": document,
                            "metadata": metadata,
                            "similarity_score": round(similarity_score, 4),
                            "distance": float(distance),
                            "rank": i + 1,
                        })

            return retrieved_docs

        except Exception as e:
            print(f"Error during retrieval: {e}")
            return []
