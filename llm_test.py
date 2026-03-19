"""
Step 1: Minimal Groq LLM invocation test
"""

import os
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq

# Ensure GROQ_API_KEY is set in your environment or .env file
api_key = os.getenv("GROQ_API_KEY")
print("GROQ_API_KEY:", api_key)  # Debug print to verify API key is loaded
if not api_key:
    raise ValueError("GROQ_API_KEY environment variable not set.")

# Create Groq LLM client
llm = ChatGroq(
    groq_api_key=api_key,
    model_name="llama-3.1-8b-instant",
    temperature=0.0
)

# Prepare a simple prompt
messages = [
    {"role": "user", "content": "France country detalis in 5 lines"}
]

# Invoke LLM and print response
response = llm.invoke("What is the capital of France?")
print("Groq LLM response:", response.content)

print("****************************")
response = llm.invoke(messages)
print("Groq LLM response:", response.content)