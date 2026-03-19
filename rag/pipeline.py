"""
RAG pipeline: document loading, splitting, embedding, and retriever setup.
"""

import os
from config.config import get_env_var
from typing import List
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OpenAIEmbeddings
from langchain.chains import RetrievalQA

class RAGPipeline:
    """
    Modular RAG pipeline for document ingestion and retrieval.
    """
    def __init__(self, file_path: str, chunk_size: int = 500, chunk_overlap: int = 50):
        self.file_path = file_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.vector_db_dir = get_env_var("CHROMA_DB_DIR", "chroma_db")
        self.openai_api_key = get_env_var("OPENAI_API_KEY")

    def load_documents(self) -> List[str]:
        """
        Load documents from a local text file.
        Returns:
            List[str]: List of document strings.
        """
        loader = TextLoader(self.file_path)
        docs = loader.load()
        return [doc.page_content for doc in docs]

    def split_documents(self, documents: List[str]) -> List[str]:
        """
        Split documents into chunks.
        Returns:
            List[str]: List of chunked document strings.
        """
        splitter = CharacterTextSplitter(
            separator="\n",
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        chunks = []
        for doc in documents:
            chunks.extend(splitter.split_text(doc))
        return chunks

    def embed_and_store(self, chunks: List[str]) -> Chroma:
        """
        Embed chunks and store in Chroma vector DB.
        Returns:
            Chroma: Vector DB instance.
        """
        embeddings = OpenAIEmbeddings(openai_api_key=self.openai_api_key)
        vectordb = Chroma.from_texts(
            texts=chunks,
            embedding=embeddings,
            persist_directory=self.vector_db_dir
        )
        return vectordb

    def get_retriever(self, vectordb: Chroma):
        """
        Get retriever from Chroma vector DB.
        Returns:
            retriever: LangChain retriever.
        """
        return vectordb.as_retriever()

    def build_retrieval_qa(self, retriever, llm):
        """
        Build RetrievalQA chain.
        Args:
            retriever: LangChain retriever.
            llm: LangChain LLM instance.
        Returns:
            RetrievalQA: QA chain.
        """
        return RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            return_source_documents=True
        )
