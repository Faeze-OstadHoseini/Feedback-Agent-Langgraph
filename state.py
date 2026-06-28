from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage

class ChatState(BaseModel):
    """
    Chat graph state - all data required for conversation processing
    """
    
    # User and room information
    room_id: str = Field(description="Chat room identifier")
    owner_id: str = Field(description="Business identifier")
    user_prompt: str = Field(description="User input message")
    sender_id: str = Field(default=0, description="Sender identifier")
    model: str = Field(default="rag", description="Model type: rag or normal")
    is_asr: bool = Field(default=False, description="Automatic speech recognition flag")
    
    # LLM and tools
    llm_response: str = Field(default="", description="Final response text to display to user")
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list, description="Tool calls from LLM")
    
    # Chat management
    messages: List[BaseMessage] = Field(default_factory=list, description="Conversation history")
    available_tools: List[Any] = Field(default_factory=list, description="Available tools for agent")
    
    # Flow control
    requires_next_step: bool = Field(default=False, description="Whether tool execution is needed")