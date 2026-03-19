"""
CLI entry point for RAG POC: runs RAG pipeline, LLM, and DeepEval evaluation.
"""

import os
from config.config import get_env_var
import logging
from llm.groq_client import GroqClient
from rag.pipeline import RAGPipeline
from evaluation.deepeval_runner import DeepEvalRunner
from tests.test_cases import test_cases

def main():
    logging.basicConfig(level=logging.INFO)
    logging.info("RAG POC CLI started.")

    # Config
    file_path = get_env_var("DOC_FILE_PATH", "sample.txt")
    chunk_size = int(get_env_var("CHUNK_SIZE", "500"))
    chunk_overlap = int(get_env_var("CHUNK_OVERLAP", "50"))
    threshold = float(get_env_var("EVAL_THRESHOLD", "0.7"))

    # RAG Pipeline
    rag = RAGPipeline(file_path, chunk_size, chunk_overlap)
    logging.info("Loading documents...")
    docs = rag.load_documents()
    logging.info(f"Loaded {len(docs)} documents.")
    chunks = rag.split_documents(docs)
    logging.info(f"Split into {len(chunks)} chunks.")
    vectordb = rag.embed_and_store(chunks)
    retriever = rag.get_retriever(vectordb)

    # LLM
    llm = GroqClient()

    # RetrievalQA chain
    qa_chain = rag.build_retrieval_qa(retriever, llm.client)

    # Run test cases
    for test_case in test_cases:
        logging.info(f"Running QA for: {test_case.input}")
        answer = qa_chain.run(test_case.input)
        test_case.actual_output = answer

    # Evaluation
    evaluator = DeepEvalRunner(threshold)
    results = evaluator.evaluate(test_cases)
    evaluator.print_results(results)

if __name__ == "__main__":
    main()
