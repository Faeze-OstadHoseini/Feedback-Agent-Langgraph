from langgraph.graph import StateGraph, END
from .state import ChatState

# Import nodes
from .nodes import AssistantNode, ToolExecutorNode




def should_continue_to_tools(state: ChatState) -> str:
    """
    Determine if we should proceed to tool execution or end the conversation
    """
    # Check if there are tool calls that need execution
    if state.tool_calls and len(state.tool_calls) > 0:
        return "call_tools"
    
    return "end_conversation"

class ChatGraphBuilder:
    """
    Builder for creating and configuring the chat graph
    """
    
    def __init__(self):
        self.nodes = {}
        self.workflow = StateGraph(ChatState)

    def register_node(self, node_class):
        """
        Register a node class with the graph
        """
        node_instance = node_class()
        self.nodes[node_instance.name] = node_instance
        self.workflow.add_node(node_instance.name, node_instance)
        return self
    
    def build(self):
        """
        Build two-stage chat graph (like medical graph)
        """
        # Register both nodes
        self.register_node(AssistantNode)
        self.register_node(ToolExecutorNode)
        
        # Configure conditional flow
        self.workflow.set_entry_point("assistant")
        
        self.workflow.add_conditional_edges(
            "assistant",
            should_continue_to_tools,
            {
                "call_tools": "tool_executor",
                "end_conversation": END,
            }
        )
        
        self.workflow.add_edge("tool_executor", END)
        
        return self.workflow.compile()