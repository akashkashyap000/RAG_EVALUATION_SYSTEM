import json
import os

from dotenv import load_dotenv

load_dotenv(override=True)
# waiting for the rate limiter must not count as a timeout
os.environ["DEEPEVAL_DISABLE_TIMEOUTS"] = "1"

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, ErrorConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_groq import ChatGroq

MAX_ROWS = None  # test first; set to None to run everything


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self, model_name="openai/gpt-oss-20b"):
        self.model_name = model_name
        # about 4 calls a minute, to stay under 8000 tokens per minute
        limiter = InMemoryRateLimiter(requests_per_second=1 / 15, max_bucket_size=1)
        self.llm = ChatGroq(
            model=model_name, temperature=0, max_retries=8, rate_limiter=limiter
        )

    def load_model(self):
        return self.llm

    def _runnable(self, schema):
        if schema is None:
            return self.llm
        return self.llm.with_structured_output(schema, method="json_schema")

    def generate(self, prompt, schema=None):
        output = self._runnable(schema).invoke(prompt)
        return output.content if schema is None else output

    async def a_generate(self, prompt, schema=None):
        output = await self._runnable(schema).ainvoke(prompt)
        return output.content if schema is None else output

    def get_model_name(self):
        return f"Groq {self.model_name}"


judge = GroqJudge()

with open("results1.jsonl", "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file if line.strip()]

results = [r for r in results if r.get("rag_result")][:MAX_ROWS]

test_cases = []
for result in results:
    context = result.get("context") or []
    if not isinstance(context, list):
        context = [context]

    test_cases.append(
        LLMTestCase(
            input=result["question"],
            actual_output=result["rag_result"],
            expected_output=result["expected_answer"],
            retrieval_context=[str(chunk) for chunk in context],
        )
    )

metrics = [
    AnswerRelevancyMetric(threshold=0.7, model=judge),
    FaithfulnessMetric(threshold=0.7, model=judge),
    ContextualRelevancyMetric(threshold=0.7, model=judge),
    GEval(
        name="Correctness",
        evaluation_steps=[
            "Check that the actual output contains the key facts in the expected output.",
            "Penalize statements that contradict the expected output.",
            "Do not penalize extra detail that does not contradict the expected output.",
        ],
        evaluation_params=[
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        threshold=0.7,
        model=judge,
    ),
]

evaluation = evaluate(
    test_cases=test_cases,
    metrics=metrics,
    # one call at a time, because of Groq's per-minute limits
    async_config=AsyncConfig(run_async=False),
    cache_config=CacheConfig(use_cache=False, write_cache=False),
    error_config=ErrorConfig(ignore_errors=True),
)

# match by question, because parallel results may come back in another order
scores = {}
for test_result in evaluation.test_results:
    row = scores.setdefault(test_result.input, {})
    for metric in test_result.metrics_data or []:
        name = metric.name.lower()
        for label, key in (
            ("answer relevancy", "answer_relevancy"),
            ("faithfulness", "faithfulness"),
            ("contextual relevancy", "context_relevancy"),
            ("correctness", "correctness"),
        ):
            if name.startswith(label):
                row[key] = metric.score

with open("evaluated_results1.jsonl", "w", encoding="utf-8") as file:
    for result in results:
        merged = {**result, **scores.get(result["question"], {})}
        file.write(json.dumps(merged, ensure_ascii=False) + "\n")

print("\nDone! Results saved to evaluated_results1.jsonl")