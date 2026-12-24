import json
import time

from dotenv import load_dotenv

load_dotenv(override=True)

from deepeval.metrics import FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from langchain_groq import ChatGroq

PATH = "evaluated_results1.jsonl"


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self):
        self.llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0, max_retries=8)

    def load_model(self):
        return self.llm

    def generate(self, prompt, schema=None):
        if schema is None:
            return self.llm.invoke(prompt).content

        llm = self.llm.with_structured_output(schema, method="json_mode")
        for attempt in range(3):
            try:
                time.sleep(15)  # stay under the per-minute limit
                return llm.invoke(prompt + "\nReturn only valid JSON.")
            except Exception as e:
                print(f"Retry {attempt + 1}: {e}")
                if attempt == 2:
                    raise

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self):
        return "Groq gpt-oss-20b"


with open(PATH, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

judge = GroqJudge()

for r in rows:
    if r.get("faithfulness") is not None:
        continue
    try:
        metric = FaithfulnessMetric(model=judge, async_mode=False)
        metric.measure(
            LLMTestCase(
                input=r["question"],
                actual_output=r["rag_result"],
                retrieval_context=r["context"],
            )
        )
        r["faithfulness"] = metric.score
        print(r["question"], "->", metric.score)
    except Exception as e:
        print(f"Still failed: {r['question']}: {e}")

with open(PATH, "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

print("Done")