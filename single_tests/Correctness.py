
from dotenv import load_dotenv

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.models.base_model import DeepEvalBaseLLM

from langchain_groq import ChatGroq


load_dotenv()


# Custom Groq LLM for DeepEval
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


# Initialize Groq evaluator
groq_model = GroqEvalModel()


# Correctness Metric
metric = GEval(
    name="Correctness",
    criteria=(
        "Evaluate whether the actual output is factually correct "
        "based on the expected output. Penalize factual errors, "
        "contradictions and unsupported claims."
    ),
    evaluation_params=[
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ],
    model=groq_model,
    threshold=0.7
)


# Test Case
test_case = LLMTestCase(
    input="What is the diet of penguins?",
    actual_output="Penguins primarily eat fish, krill and squid.",
    expected_output="Penguins eat fish, krill and squid."
)


# Run Evaluation
metric.measure(test_case)


# Display Results
print("\nCORRECTNESS EVALUATION")
print("Score:", metric.score)
print("Reason:", metric.reason)
print("Success:", metric.is_successful())

