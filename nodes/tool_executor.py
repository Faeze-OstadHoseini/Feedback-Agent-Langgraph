from typing import Dict, Any, List
from langchain_core.messages import ToolMessage
from .base import BaseNode
from ..state import ChatState
from ..tools import ToolRegistry, tool_registry


class ToolExecutorNode(BaseNode):
    """Node for executing tools - similar to call_tool in medical graph"""
    
    def __init__(self, tool_registry: ToolRegistry = tool_registry):
        super().__init__("tool_executor")
        self.tool_registry = tool_registry

    async def execute(self, state: ChatState) -> Dict[str, Any]:
        """Execute tools and return results - no additional AI response"""
        try:
            print(f"🛠️ Executing {len(state.tool_calls)} tool calls")
            
            if not state.tool_calls or not self.tool_registry:
                return {
                    "messages": [],
                    "tool_calls": [],
                    "requires_next_step": False
                }
            
            tool_results = []
            for tool_call in state.tool_calls:
                tool_name = tool_call.get('name')
                tool_args = tool_call.get('args', {})
                tool_call_id = tool_call.get('id')
                
                tool_instance = self.tool_registry.get_tool(tool_name)
                
                if tool_instance:
                    try:
                        tool_func = tool_instance.get_tool()
                        result = tool_func.invoke(tool_args)
                        
                        tool_results.append(
                            ToolMessage(content=str(result), tool_call_id=tool_call_id)
                        )
                        print(f"✅ Executed: {tool_name}")
                        
                    except Exception as e:
                        error_msg = f"Error: {str(e)}"
                        tool_results.append(
                            ToolMessage(content=error_msg, tool_call_id=tool_call_id)
                        )
                        print(f"❌ Failed: {tool_name} - {e}")
                else:
                    error_msg = f"Tool not found: {tool_name}"
                    tool_results.append(
                        ToolMessage(content=error_msg, tool_call_id=tool_call_id)
                    )
                    print(f"⚠️ Not found: {tool_name}")
            
            return {
                "messages": tool_results,
                "tool_calls": [],
                "requires_next_step": False
            }
                
        except Exception as e:
            print(f"Tool executor error: {e}")
            return {
                "messages": [],
                "tool_calls": [],
                "requires_next_step": False
            }