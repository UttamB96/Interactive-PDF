#!/usr/bin/env python3
"""
PDF Question-Answering System with RAG
Usage: python main.py <pdf_file1> <pdf_file2> ...
"""

import os
import sys
from typing import List

from dotenv import load_dotenv

from app.chunker import TextChunker
from app.embedder import OllamaEmbedder
from app.llm_client import OllamaClient
from app.pdf_extractor import PDFExtractor
from app.vector_store import VectorStore

# Load environment variables
load_dotenv()


class PDFQASystem:
    """Main system for PDF question-answering with RAG."""

    def __init__(self, ollama_model: str = "dolphin-llama"):
        """Initialize all components."""
        print("Initializing PDF QA System...")
        self.extractor = PDFExtractor()
        self.chunker = TextChunker(chunk_size=500, overlap=50)
        self.embedder = OllamaEmbedder()
        self.vector_store = VectorStore()
        self.llm = OllamaClient(model=ollama_model)
        self.ready = False
        print("System initialized!\n")

    def load_pdfs(self, pdf_paths: List[str]):
        """Load and process multiple PDFs."""
        print(f"Loading {len(pdf_paths)} PDF(s)...")

        # Validate files exist
        for path in pdf_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"PDF not found: {path}")

        # Extract text from PDFs
        print("\n1. Extracting text from PDFs...")
        documents = self.extractor.extract_from_multiple(pdf_paths)
        print(f"   Extracted {len(documents)} pages")

        # Chunk documents
        print("\n2. Chunking documents...")
        chunks = self.chunker.chunk_documents(documents)
        print(f"   Created {len(chunks)} chunks")

        # Generate embeddings
        print("\n3. Generating embeddings...")
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedder.embed_texts(texts)
        print(f"   Generated {len(embeddings)} embeddings")

        # Store in vector database
        print("\n4. Storing in vector database...")
        self.vector_store.add_documents(chunks, embeddings)

        self.ready = True
        print("\n✓ PDFs loaded and ready for questions!\n")

    def ask(self, question: str, n_context: int = 5) -> str:
        """Ask a question about the loaded PDFs."""
        if not self.ready:
            return "Error: No PDFs loaded. Please load PDFs first."

        # Embed the question
        question_embedding = self.embedder.embed_texts([question])[0]

        # Retrieve relevant chunks
        results = self.vector_store.query(question_embedding, n_results=n_context)

        if not results["documents"][0]:
            return "No relevant context found in the documents."

        # Extract context chunks and metadata
        context_chunks = results["documents"][0]
        metadatas = results["metadatas"][0]

        # Create prompt with context
        prompt = self.llm.create_rag_prompt(question, context_chunks)

        # Generate answer
        answer = self.llm.generate(prompt)

        # Add source information
        sources = self._format_sources(metadatas)
        full_answer = f"{answer}\n\n{sources}"

        return full_answer

    def _format_sources(self, metadatas: List[dict]) -> str:
        """Format source citations."""
        unique_sources = {}
        for meta in metadatas:
            source = meta.get("source", "Unknown")
            page = meta.get("page", "Unknown")

            if source not in unique_sources:
                unique_sources[source] = set()
            unique_sources[source].add(page)

        sources_text = "Sources:"
        for source, pages in unique_sources.items():
            pages_sorted = sorted([int(p) for p in pages if p != "Unknown"])
            pages_str = ", ".join(map(str, pages_sorted))
            sources_text += f"\n- {os.path.basename(source)} (pages: {pages_str})"

        return sources_text

    def interactive_session(self):
        """Run interactive Q&A session."""
        print("=" * 60)
        print("Interactive Q&A Session")
        print("=" * 60)
        print("Type your questions (or 'quit' to exit)\n")

        while True:
            try:
                question = input("\n🤔 Your question: ").strip()

                if not question:
                    continue

                if question.lower() in ["quit", "exit", "q"]:
                    print("\nGoodbye!")
                    break

                print("\n💭 Thinking...\n")
                answer = self.ask(question)
                print(f"📝 Answer:\n{answer}\n")
                print("-" * 60)

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {str(e)}\n")


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: python main.py <pdf_file1> <pdf_file2> ...")
        print("Example: python main.py document1.pdf document2.pdf")
        sys.exit(1)

    pdf_paths = sys.argv[1:]

    try:
        # Initialize system
        qa_system = PDFQASystem(ollama_model="dolphin-llama")

        # Load PDFs
        qa_system.load_pdfs(pdf_paths)

        # Start interactive session
        qa_system.interactive_session()

    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
