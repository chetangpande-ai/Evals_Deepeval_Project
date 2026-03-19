"""
Step 3: Minimal DeepEval evaluation for RAG output
"""

import os
from dotenv import load_dotenv
load_dotenv()

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, HallucinationMetric
from deepeval.test_case import LLMTestCase
from evaluation.groq_deepeval_model import GroqDeepEvalModel

# Example test case
input_question = "What is the capital of France?"
model_answer = "Paris"
expected_output = "Paris"
retrieval_context=[
        "Paris is the capital of France."
    ]

# Create LLMTestCase
case = LLMTestCase(
    input=input_question,
    expected_output=expected_output,
    actual_output=model_answer,
    retrieval_context=retrieval_context,
    context=retrieval_context
)

# Add metrics with custom Groq model
groq_model = GroqDeepEvalModel()
metrics = [
    AnswerRelevancyMetric(model=groq_model),
    FaithfulnessMetric(model=groq_model),
    HallucinationMetric(model=groq_model)
]

# Evaluate and print results
scores = {}
passed = True
threshold = float(os.getenv("EVAL_THRESHOLD", "0.7"))
for metric in metrics:
    
    metric.measure(case)
    score = metric.score
    scores[metric.__class__.__name__] = score
    if score < threshold:
        passed = False

print(f"Question: {input_question}")
print(f"Model Answer: {model_answer}")
print(f"Expected Output: {expected_output}")
print("Metric Scores:")
for metric, score in scores.items():
    print(f"  {metric}: {score:.2f}")
print(f"Result: {'PASS' if passed else 'FAIL'}")
