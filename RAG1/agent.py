from dotenv import load_dotenv

load_dotenv(override=True)

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_groq import ChatGroq

from .prompts import system_agent_prompt
from .tools import collecting_info

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_retries=5)

# No response_format: the model replies in plain text, so no JSON parsing can fail
agent = create_agent(
    model=llm,
    tools=[collecting_info],
    system_prompt=system_agent_prompt,
)


def ask(question) -> dict:
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    messages = result["messages"]

    return {
        "answer": messages[-1].content,
        # exactly what the retrieval tool returned, not the LLM's copy of it
        "context": [str(m.content) for m in messages if m.type == "tool"],
    }


if __name__ == "__main__":
    print(ask("What is the diet of penguins?"))