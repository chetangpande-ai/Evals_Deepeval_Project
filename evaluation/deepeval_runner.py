"""
DeepEval runner: metrics and evaluation logic for RAG output.
"""

import logging
from typing import List, Dict, Any
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, HallucinationMetric
from deepeval.test_case import LLMTestCase

class DeepEvalRunner:
    """
    Runs DeepEval metrics on LLM outputs.
    """
    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold
        self.metrics = [
            AnswerRelevancyMetric(),
            FaithfulnessMetric(),
            HallucinationMetric()
        ]

    def evaluate(self, test_cases: List[LLMTestCase]) -> List[Dict[str, Any]]:
        """
        Evaluate LLM outputs using DeepEval metrics.
        Args:
            test_cases: List of LLMTestCase objects.
        Returns:
            List[Dict]: Structured results per test case.
        """
        results = []
        for idx, test_case in enumerate(test_cases):
            logging.info(f"Evaluating test case {idx+1}: {test_case.input}")
            scores = {}
            passed = True
            for metric in self.metrics:
                score = metric.evaluate(test_case)
                scores[metric.__class__.__name__] = score
                if score < self.threshold:
                    passed = False
            result = {
                "question": test_case.input,
                "model_answer": test_case.actual_output,
                "expected_output": test_case.expected_output,
                "scores": scores,
                "pass": passed
            }
            results.append(result)
        return results

    def print_results(self, results: List[Dict[str, Any]]):
        """
        Print structured evaluation results.
        """
        for idx, res in enumerate(results):
            print(f"\nTest Case {idx+1}")
            print(f"Question: {res['question']}")
            print(f"Model Answer: {res['model_answer']}")
            print(f"Expected Output: {res['expected_output']}")
            print("Metric Scores:")
            for metric, score in res["scores"].items():
                print(f"  {metric}: {score:.2f}")
            print(f"Result: {'PASS' if res['pass'] else 'FAIL'}")
