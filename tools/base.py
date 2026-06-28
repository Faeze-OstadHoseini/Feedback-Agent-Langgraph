# tools/base_tool.py
from abc import ABC, abstractmethod
from langchain.tools import BaseTool
from pydantic import BaseModel, Field, ValidationError
from typing import Type, Any
import json

class BaseTool(ABC):
    """Base class for creating standardized tools"""
    
    def __init__(
        self,
        name: str,
        description: str,
        args_schema: Type[BaseModel],
    ):
        self.name = name
        self._description = description
        self.args_schema = args_schema
        
        self.tool_function = self._create_tool_function()

    def _create_tool_function(self):
        """Create tool function using decorator"""
        from langchain.tools import tool
        
        @tool(self.name, args_schema=self.args_schema)
        def tool_function(**kwargs) -> str:
            return self._execute_tool(**kwargs)
        
        tool_function.__doc__ = self._description
        return tool_function

    def _execute_tool(self, **kwargs) -> str:
        """Execute tool with error handling and validation"""
        try:
            validated_data = self.args_schema(**kwargs)
            return self.action(validated_data)
        except ValidationError as e:
            return f"Data validation error: {str(e)}"
        except Exception as e:
            return f"System error: {str(e)}"

    @abstractmethod
    def action(self, validated_data: BaseModel) -> str:
        """This should be implemented by subclasses."""
        pass

    def get_tool(self):
        """Get tool for use in LangGraph"""
        return self.tool_function
