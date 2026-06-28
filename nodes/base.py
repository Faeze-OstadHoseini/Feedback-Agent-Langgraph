# nodes/base_node.py
from abc import ABC, abstractmethod
from typing import Dict, Any
from ..state import ChatState
from ..models.gpt import ChatGPT

class BaseNode(ABC):
    """Base class for all graph nodes"""
    
    def __init__(self, name: str, model: ChatGPT = ChatGPT()):
        self.name = name
        self.model = model
    
    @abstractmethod
    async def execute(self, state: ChatState) -> Dict[str, Any]:
        """Execute node logic"""
        pass
    
    async def __call__(self, state: ChatState):
        """Make node callable for LangGraph"""
        return await self.execute(state)