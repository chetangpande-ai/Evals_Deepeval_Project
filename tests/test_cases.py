"""
Test cases for RAG evaluation using DeepEval.
"""

from deepeval.test_case import LLMTestCase

# Example test cases (input, expected_output)
test_cases = [
    LLMTestCase(
        input="What is the capital of France?",
        expected_output="Paris",
        actual_output="Paris"
    ),
    LLMTestCase(
        input="Who wrote 'Pride and Prejudice'?",
        expected_output="Jane Austen",
        actual_output="Jane Austen"
    ),
    LLMTestCase(
        input="What is the largest planet in our solar system?",
        expected_output="Jupiter",
        actual_output="Jupiter"
    ),
    LLMTestCase(
        input="What year did the Apollo 11 land on the moon?",
        expected_output="1969",
        actual_output="1969"
    ),
    LLMTestCase(
        input="What is the chemical symbol for water?",
        expected_output="H2O",
        actual_output="H2O"
    )
]
