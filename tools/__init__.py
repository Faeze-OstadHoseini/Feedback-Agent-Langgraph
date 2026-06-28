from typing import Dict, Any, List
from .customer_feedback import CustomerFeedbackTool

class ToolRegistry:
    """Central registry for managing all available tools"""
    
    def __init__(self):
        self._tools = {}
    
    def register_tool(self, tool_instance: Any) -> None:
        """Register a tool instance with the registry"""
        tool_name = tool_instance.name
        self._tools[tool_name] = tool_instance
        print(f"✅ Registered tool: {tool_name}")
    
    def get_tool(self, tool_name: str) -> Any:
        """Get a tool by name"""
        return self._tools.get(tool_name)
    
    def get_all_tools(self) -> List[Any]:
        """Get all registered tools"""
        return list(self._tools.values())
    
    def get_tool_definitions(self) -> List[Any]:
        """Get tool definitions for model binding"""
        return [tool.get_tool() for tool in self._tools.values()]

    def get_tools_list(self):
        """Return list of tool instances for binding"""
        return [tool.get_tool() for tool in self._tools.values()]

# Singleton instance
tool_registry = ToolRegistry()
tool_registry.register_tool(CustomerFeedbackTool())
