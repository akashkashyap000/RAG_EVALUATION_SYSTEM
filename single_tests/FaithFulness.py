from dotenv import load_dotenv

from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from deepeval.models.base_model import DeepEvalBaseLLM

from langchain_groq import ChatGroq

load_dotenv()


# Custom Groq Evaluator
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


# Initialize Groq
groq_model = GroqEvalModel()


# Faithfulness Metric
metric = FaithfulnessMetric(
    threshold=0.7,
    model=groq_model
)


# Test Case
test_case = LLMTestCase(
    input="What is the diet of penguins?",

    actual_output="Penguins primarily eat fish, krill and squid.",

    retrieval_context=[
        "Penguins eat fish, krill and squid. "
        "Their diet depends on their species and habitat."
    ]
)


# Run Evaluation
metric.measure(test_case)


# Results
print("\nFAITHFULNESS EVALUATION")
print("Score:", metric.score)
print("Reason:", metric.reason)
print("Success:", metric.is_successful())