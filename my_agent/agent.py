from typing import Literal, TypedDict

from langchain.chat_models.fake import FakeListChatModel
from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph
from my_agent.utils import nodes as node_utils
from my_agent.utils.nodes import call_model, should_continue, tool_node
from my_agent.utils.state import AgentState, InputState, OutputState


# Define the config
class GraphConfig(TypedDict):
    model_name: Literal["anthropic", "openai"]


# Define a new graph
workflow = StateGraph(AgentState, output=OutputState, config_schema=GraphConfig)

# Define the two nodes we will cycle between
workflow.add_node("agent", call_model)
workflow.add_node("action", tool_node)

# Set the entrypoint as `agent`
# This means that this node is the first one called
workflow.set_entry_point("agent")

# We now add a conditional edge
workflow.add_conditional_edges(
    # First, we define the start node. We use `agent`.
    # This means these are the edges taken after the `agent` node is called.
    "agent",
    # Next, we pass in the function that will determine which node is called next.
    should_continue,
    # Finally we pass in a mapping.
    # The keys are strings, and the values are other nodes.
    # END is a special node marking that the graph should finish.
    # What will happen is we will call `should_continue`, and then the output of that
    # will be matched against the keys in this mapping.
    # Based on which one it matches, that node will then be called.
    {
        # If `tools`, then we call the tool node.
        "continue": "action",
        # Otherwise we finish.
        "end": END,
    },
)

# Add conditional edges for the action node so we can stop after the desired loop count
workflow.add_conditional_edges(
    "action",
    should_continue,
    {
        "continue": "agent",
        "end": END,
    },
)

# Finally, we compile it!
# This compiles it into a LangChain Runnable,
# meaning you can use it as you would any other runnable
graph = workflow.compile().with_config({"recursion_limit":100}) 

if __name__ == "__main__":
    input_payload = node_utils.INPUT_PAYLOAD

    node_utils.llm = FakeListChatModel(
        responses=list(node_utils.PREGENERATED_AGENT_OUTPUTS)
    )
    node_utils._get_model.cache_clear()

    initial_state = {
        "question": input_payload,
        "messages": [HumanMessage(content=input_payload)],
        "iteration": 0,
        "answer": "",
    }

    result = graph.invoke(initial_state)
    print(f"Completed iterations: {result.get('iteration', 0)}")
