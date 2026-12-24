import json

from dotenv import load_dotenv

load_dotenv(override=True)

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams
from langchain_groq import ChatGroq


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self, model_name="openai/gpt-oss-120b"):
        self.model_name = model_name
        # max_retries waits and retries on Groq rate limits
        self.llm = ChatGroq(model=model_name, temperature=0, max_retries=8)

    def load_model(self):
        return self.llm

    def generate(self, prompt, schema=None):
        if schema is None:
            return self.llm.invoke(prompt).content
        return self.llm.with_structured_output(schema, method="json_schema").invoke(prompt)

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self):
        return f"Groq {self.model_name}"


judge = GroqJudge()
settings = {"model": judge, "threshold": 0.7, "async_mode": False}

metrics = {
    "answer_relevancy": AnswerRelevancyMetric(**settings),
    "faithfulness": FaithfulnessMetric(**settings),
    "context_relevancy": ContextualRelevancyMetric(**settings),
    "correctness": GEval(
        name="Correctness",
        criteria="Determine whether the actual output is factually correct based on the expected output.",
        evaluation_params=[
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        **settings,
    ),
}

with open("results1.jsonl", "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file if line.strip()]

with open("evaluated_results1.jsonl", "w", encoding="utf-8") as output:
    for i, result in enumerate(results, start=1):
        print(f"\nEvaluating test {i}/{len(results)}")

        if not result.get("rag_result"):
            print("Skipped: no RAG answer")
            continue

        context = result.get("context") or []
        if not isinstance(context, list):
            context = [context]

        test_case = LLMTestCase(
            input=result["question"],
            actual_output=result["rag_result"],
            expected_output=result["expected_answer"],
            retrieval_context=[str(chunk) for chunk in context],
        )

        scores = {}
        for name, metric in metrics.items():
            try:
                metric.measure(test_case)
                scores[name] = metric.score
            except Exception as e:
                print(f"{name} error: {e}")
                scores[name] = None
            print(f"{name}: {scores[name]}")

        output.write(json.dumps({**result, **scores}, ensure_ascii=False) + "\n")
        output.flush()  # keeps finished rows if the run stops

print("\nDone! Results saved to evaluated_results1.jsonl")