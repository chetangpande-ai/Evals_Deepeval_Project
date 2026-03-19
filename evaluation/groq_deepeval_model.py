"""
Custom DeepEval LLM wrapper for Groq (LangChain ChatGroq).
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from deepeval.models.base_model import DeepEvalBaseLLM

load_dotenv()

class GroqDeepEvalModel(DeepEvalBaseLLM):
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set")

        self.model = ChatGroq(
            model_name="llama-3.1-8b-instant",
            groq_api_key=api_key,
            temperature=0
        )

    def load_model(self):   # ✅ REQUIRED
        return self.model

    def generate(self, prompt: str) -> str:
        response = self.model.invoke([
            HumanMessage(content=prompt)
        ])
        return response.content

    async def a_generate(self, prompt: str) -> str:
        response = await self.model.ainvoke([
            HumanMessage(content=prompt)
        ])
        return response.content

    def get_model_name(self):
        return "Groq-Llama3.1"