
from dotenv import load_dotenv

from deepeval.metrics import ContextualRelevancyMetric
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


# Test Case
test_case = LLMTestCase(
    input="Where do penguins live?",

    actual_output=(
        "Penguins live in a variety of environments in the "
        "Southern Hemisphere. They are commonly associated "
        "with the icy coasts of Antarctica, but they also "
        "inhabit the cool shores of South America, southern "
        "Africa, and even the Galapagos Islands near the equator."
    ),

    retrieval_context=[
        "Penguins are flightless seabirds that are specially "
        "adapted for life in the Southern Hemisphere."
    ]
)


# Contextual Relevancy Metric
metric = ContextualRelevancyMetric(
    threshold=0.7,
    model=groq_model
)


# Run Evaluation
metric.measure(test_case)


# Display Results
print("\nCONTEXTUAL RELEVANCY EVALUATION")
print("Score:", metric.score)
print("Reason:", metric.reason)
print("Passed:", metric.is_successful())
