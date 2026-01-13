import json
from typing import Dict, List

import requests


class OllamaClient:
    """Client for interacting with Ollama API."""

    def __init__(
        self, base_url: str = "http://localhost:11434", model: str = "dolphin-llama"
    ):
        """Initialize Ollama client."""
        self.base_url = base_url
        self.model = model
        self.api_url = f"{base_url}/api/generate"

    def generate(self, prompt: str, context: List[Dict[str, str]] = None) -> str:
        """Generate response from Ollama model."""
        payload = {"model": self.model, "prompt": prompt, "stream": False}

        if context:
            payload["context"] = context

        try:
            response = requests.post(self.api_url, json=payload)
            response.raise_for_status()
            result = response.json()
            return result.get("response", "")
        except requests.exceptions.RequestException as e:
            return f"Error communicating with Ollama: {str(e)}"

    def create_rag_prompt(self, question: str, context_chunks: List[str]) -> str:
        """Create a prompt with retrieved context for RAG."""
        context_text = "\n\n---\n\n".join(
            [f"[Source {i + 1}]\n{chunk}" for i, chunk in enumerate(context_chunks)]
        )

        prompt = f"""You are a helpful assistant answering questions based on provided document excerpts.

Context from documents:
{context_text}

Question: {question}

Answer the question based on the context provided above. If the context doesn't contain relevant information, say so. Be concise and accurate."""

        return prompt
