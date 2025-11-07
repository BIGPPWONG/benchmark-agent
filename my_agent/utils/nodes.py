import asyncio
from functools import lru_cache

from langchain.chat_models.fake import FakeListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

TARGET_TOKEN_COUNT = 2000
ITERATIONS = 25


def _memoized_tokens(prefix: str) -> str:
    return " ".join(f"{prefix}_{i}" for i in range(TARGET_TOKEN_COUNT))


PREGENERATED_AGENT_OUTPUTS = [
    _memoized_tokens(f"agent_output_{i + 1}") for i in range(ITERATIONS)
]
PREGENERATED_TOOL_OUTPUTS = [
    _memoized_tokens(f"tool_output_{i + 1}") for i in range(ITERATIONS)
]
INPUT_PAYLOAD = _memoized_tokens("input_token")

llm = FakeListChatModel(responses=list(PREGENERATED_AGENT_OUTPUTS))

def should_continue(state):
    iteration = state.get("iteration", 0)
    if iteration >= ITERATIONS:
        return "end"
    return "continue"


system_prompt = """Be a helpful assistant"""


async def call_model(state, config):
    iteration = state.get("iteration", 0)
    messages = list(state.get("messages", []))
    recent_messages = messages[-1:] if messages else []
    model_name = config.get("configurable", {}).get("model_name", "anthropic")
    model = llm
    prompt_messages = [SystemMessage(content=system_prompt)] + recent_messages
    last_input = recent_messages[0].content if recent_messages else ""
    input_tokens = len(last_input.split())
    response = await llm.ainvoke(prompt_messages)
    if isinstance(response, str):
        response_message: BaseMessage = AIMessage(content=response)
    else:
        response_message = response
    output_tokens = len(response_message.content.split())
    # print(
    #     f"Agent iteration {iteration + 1}: input_tokens≈{input_tokens}, output_tokens≈{output_tokens}"
    # )
    return {
        "messages": [response_message],
        "answer": response_message.content,
        "iteration": iteration,
    }


# Define the function to execute tools
async def tool_node(state):
    iteration = state.get("iteration", 0)
    messages = list(state.get("messages", []))
    last_agent_message = messages[-1].content if messages else ""
    input_tokens = len(last_agent_message.split())
    index = min(iteration, ITERATIONS - 1)
    content = PREGENERATED_TOOL_OUTPUTS[index]
    output_tokens = len(content.split())
    # print(
    #     f"Action iteration {iteration + 1}: input_tokens≈{input_tokens}, output_tokens≈{output_tokens}"
    # )
    await asyncio.sleep(0)
    return {"messages": [HumanMessage(content=content)], "iteration": iteration + 1}
