
from dotenv import load_dotenv

from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.models.base_model import DeepEvalBaseLLM

from langchain_groq import ChatGroq


load_dotenv()


# Groq LLM for DeepEval
class GroqEvalModel(DeepEvalBaseLLM):

    def __init__(self):
        self.model = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0
        )

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        response = self.model.invoke(prompt)
        return response.content

    async def a_generate(self, prompt: str) -> str:
        response = await self.model.ainvoke(prompt)
        return response.content

    def get_model_name(self):
        return "Groq GPT OSS 120B"


# Initialize evaluator
groq_model = GroqEvalModel()

metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=groq_model,
    include_reason=True,
    async_mode=False
)


# Test case
test_case = LLMTestCase(
    input="What is the diet of penguins?",
    actual_output="Penguins primarily eat fish, krill and squid."
)


# Evaluate
metric.measure(test_case)

print("Answer Relevancy Score:", metric.score)
print("Reason:", metric.reason)
print("Success:", metric.is_successful())
