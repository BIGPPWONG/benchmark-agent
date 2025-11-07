from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages

# Define input schema
class InputState(TypedDict):
    question: str

# Define output schema
class OutputState(TypedDict):
    answer: str

class AgentState(TypedDict, InputState, OutputState):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    iteration: int
