"""
Step 2: Minimal RAG pipeline and retriever test (Gemini embeddings)
"""

import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Ensure GEMINI_API_KEY is set in your .env file
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY environment variable not set.")

# Load document
file_path = os.getenv("DOC_FILE_PATH", "sample.txt")
loader = TextLoader(file_path)
docs = loader.load()
print(f"Loaded {len(docs)} document(s)")

# Split document into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = []
for doc in docs:
    chunks.extend(splitter.split_text(doc.page_content))
print(f"Split into {len(chunks)} chunks")

# Embed and store in Chroma using Gemini embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

vectordb = Chroma.from_texts(texts=chunks, embedding=embeddings, persist_directory="chroma_db")
retriever = vectordb.as_retriever()
print("Retriever is ready.")

# Test retrieval
query = "What is the capital of France?"
results = retriever.invoke(query)
print("Retrieved documents:")
for doc in results:
    print(doc.page_content)