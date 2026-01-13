import uuid
from typing import Dict, List

import chromadb
from chromadb.config import Settings


class VectorStore:
    """Manage ChromaDB vector store for document retrieval."""

    def __init__(
        self,
        collection_name: str = "pdf_documents",
        persist_directory: str = "./chroma_db",
    ):
        """Initialize ChromaDB client and collection."""
        self.client = chromadb.Client(
            Settings(persist_directory=persist_directory, anonymized_telemetry=False)
        )

        # Delete existing collection if it exists (for fresh start each session)
        try:
            self.client.delete_collection(name=collection_name)
        except:
            pass

        self.collection = self.client.create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
        print(f"Initialized vector store: {collection_name}")

    def add_documents(
        self, chunks: List[Dict[str, any]], embeddings: List[List[float]]
    ):
        """Add document chunks with their embeddings to the vector store."""
        ids = [str(uuid.uuid4()) for _ in chunks]
        texts = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

        # Convert metadata to strings (ChromaDB requirement)
        metadatas = [self._serialize_metadata(m) for m in metadatas]

        self.collection.add(
            ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas
        )
        print(f"Added {len(chunks)} chunks to vector store")

    def query(self, query_embedding: List[float], n_results: int = 5) -> Dict:
        """Query the vector store with an embedding."""
        results = self.collection.query(
            query_embeddings=[query_embedding], n_results=n_results
        )
        return results

    def _serialize_metadata(self, metadata: Dict) -> Dict:
        """Convert metadata values to strings for ChromaDB."""
        return {k: str(v) for k, v in metadata.items()}
