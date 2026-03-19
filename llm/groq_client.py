"""
Groq LLM client wrapper using LangChain's ChatGroq.
Configurable via environment variables.
"""

import os
from typing import Any, Dict
from langchain_groq import ChatGroq

class GroqClient:
    """
    Wrapper for Groq LLM using LangChain's ChatGroq.
    """
    def __init__(self, model: str = None, temperature: float = 0.0):
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY environment variable not set.")
        self.model = model or os.getenv("GROQ_MODEL", "llama3-70b-8192")
        self.temperature = temperature
        self.client = ChatGroq(
            groq_api_key=self.api_key,
            model_name=self.model,
            temperature=self.temperature
        )

    def chat(self, messages: list[Dict[str, Any]]) -> str:
        """
        Send chat messages to Groq LLM and return the response.
        Args:
            messages: List of dicts with 'role' and 'content'.
        Returns:
            str: Model response.
        """
        response = self.client(messages)
        return response.content
