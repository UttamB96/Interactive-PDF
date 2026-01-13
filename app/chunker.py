from typing import Dict, List


class TextChunker:
    """Chunk text into smaller pieces suitable for embedding and retrieval."""

    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        """
        Args:
            chunk_size: Target number of words per chunk
            overlap: Number of words to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_documents(self, documents: List[Dict[str, any]]) -> List[Dict[str, any]]:
        """Chunk documents while preserving metadata."""
        chunked_docs = []

        for doc in documents:
            text = doc["text"]
            metadata = doc["metadata"]

            # Split into sentences for better semantic boundaries
            sentences = self._split_into_sentences(text)

            current_chunk = []
            current_word_count = 0

            for sentence in sentences:
                sentence_words = sentence.split()
                word_count = len(sentence_words)

                # If single sentence exceeds chunk size, add it as its own chunk
                if word_count > self.chunk_size:
                    if current_chunk:
                        chunked_docs.append(
                            self._create_chunk(
                                " ".join(current_chunk), metadata, len(chunked_docs)
                            )
                        )
                        current_chunk = []
                        current_word_count = 0

                    chunked_docs.append(
                        self._create_chunk(sentence, metadata, len(chunked_docs))
                    )
                    continue

                # If adding this sentence exceeds chunk size, save current chunk
                if current_word_count + word_count > self.chunk_size and current_chunk:
                    chunked_docs.append(
                        self._create_chunk(
                            " ".join(current_chunk), metadata, len(chunked_docs)
                        )
                    )

                    # Start new chunk with overlap
                    overlap_sentences = self._get_overlap_sentences(current_chunk)
                    current_chunk = overlap_sentences
                    current_word_count = sum(len(s.split()) for s in current_chunk)

                current_chunk.append(sentence)
                current_word_count += word_count

            # Add remaining chunk
            if current_chunk:
                chunked_docs.append(
                    self._create_chunk(
                        " ".join(current_chunk), metadata, len(chunked_docs)
                    )
                )

        return chunked_docs

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        import re

        # Simple sentence splitting on period, exclamation, question mark
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _get_overlap_sentences(self, sentences: List[str]) -> List[str]:
        """Get last few sentences for overlap."""
        overlap_words = 0
        overlap_sentences = []

        for sentence in reversed(sentences):
            words = len(sentence.split())
            if overlap_words + words > self.overlap:
                break
            overlap_sentences.insert(0, sentence)
            overlap_words += words

        return overlap_sentences

    def _create_chunk(
        self, text: str, original_metadata: Dict, chunk_id: int
    ) -> Dict[str, any]:
        """Create a chunk with metadata."""
        metadata = original_metadata.copy()
        metadata["chunk_id"] = chunk_id
        return {"text": text, "metadata": metadata}
