import hashlib
import os
import chromadb
import numpy as np
from typing import List, Any


def make_chunk_id(source_file: str, page: Any, content: str) -> str:
    """Create a deterministic content-hash ID so re-ingestion is idempotent."""
    normalized = " ".join(content.split())
    payload = f"{source_file}|{page}|{normalized}".encode("utf-8")
    return f"doc_{hashlib.sha256(payload).hexdigest()[:24]}"


class VectorStore:
    """Manages document embeddings in a ChromaDB vector store"""
    
    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "data/vector_store"):
        """
        Initialize the vector store
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the vector store
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        """Initialize ChromaDB client and collection"""
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            
            # Get or create collection using cosine distance space
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": "cosine",
                    "description": "Enterprise document embeddings for RAG",
                },
            )
            self.space = (self.collection.metadata or {}).get("hnsw:space", "l2")
            if self.space != "cosine":
                print(
                    f"[WARNING] Collection '{self.collection_name}' uses '{self.space}' distance "
                    "instead of 'cosine'. Run scripts/rebuild_index.py to migrate."
                )
            print(f"Vector store initialized. Collection: {self.collection_name} (space={self.space})")
            print(f"Existing documents in collection: {self.collection.count()}")
            
        except Exception as e:
            print(f"Error initializing vector store: {e}")
            raise

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        """
        Add documents and their embeddings to the vector store
        
        Args:
            documents: List of LangChain documents
            embeddings: Corresponding embeddings for the documents
        """
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")
        
        print(f"Adding {len(documents)} documents to vector store...")
        
        # Deduplicate within the incoming batch as well as against existing IDs
        deduped = {}
        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            metadata = dict(doc.metadata)
            source_file = str(metadata.get("source_file", metadata.get("source", "unknown")))
            page = metadata.get("page", "unknown")
            doc_id = make_chunk_id(source_file, page, doc.page_content)

            if doc_id in deduped:
                continue

            metadata["doc_index"] = i
            metadata["content_length"] = len(doc.page_content)
            deduped[doc_id] = (metadata, doc.page_content, embedding.tolist())

        ids = list(deduped.keys())
        metadatas = [v[0] for v in deduped.values()]
        documents_text = [v[1] for v in deduped.values()]
        embeddings_list = [v[2] for v in deduped.values()]

        try:
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings_list,
                metadatas=metadatas,
                documents=documents_text,
            )
            print(f"Successfully upserted {len(ids)} unique chunks (from {len(documents)} input chunks)")
            print(f"Total documents in collection: {self.collection.count()}")

        except Exception as e:
            print(f"Error adding documents to vector store: {e}")
            raise
