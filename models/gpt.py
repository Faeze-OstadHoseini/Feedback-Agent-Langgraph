# models/gpt.py
from typing import List, Dict, Any, Optional, Union
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from pydantic import BaseModel
import openai
import json
import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
from dotenv import load_dotenv

load_dotenv()

class ChatGPT:
    """
    ChatGPT model wrapper with support for:
    - Chat completion with tools
    - Structured output (Pydantic models)
    - Embedding generation
    """
    
    def __init__(
        self,
        model_name: str = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1000
    ):
        self.model_name = model_name or os.getenv("MODEL_NAME", "gpt-4o-mini")
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Initialize OpenAI client
        self.client = openai.AsyncOpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        )
        
        self.executor = ThreadPoolExecutor(max_workers=4)
    
    def _convert_messages(self, input_queries: List[Union[dict, BaseMessage, str]]) -> List[dict]:
        """Convert various message formats to OpenAI format"""
        messages = []
        for msg in input_queries:
            if isinstance(msg, str):
                messages.append({"role": "user", "content": msg})
            elif isinstance(msg, dict):
                if "type" in msg:
                    role = msg["type"]
                    if role == "system":
                        messages.append({"role": "system", "content": msg["content"]})
                    elif role == "human" or role == "user":
                        messages.append({"role": "user", "content": msg["content"]})
                    elif role == "assistant":
                        messages.append({"role": "assistant", "content": msg["content"]})
                else:
                    messages.append(msg)
            elif isinstance(msg, BaseMessage):
                if isinstance(msg, SystemMessage):
                    messages.append({"role": "system", "content": msg.content})
                elif isinstance(msg, HumanMessage):
                    messages.append({"role": "user", "content": msg.content})
                elif isinstance(msg, AIMessage):
                    messages.append({"role": "assistant", "content": msg.content})
            else:
                messages.append({"role": "user", "content": str(msg)})
        
        return messages
    
    async def embedQuery(self, query: str) -> List[float]:
        """
        Generate embedding for a query using OpenAI's embedding model
        """
        try:
            embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
            response = await self.client.embeddings.create(
                model=embedding_model,
                input=query,
                encoding_format="float"
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"⚠️ Embedding error: {e}")
            # Fallback: return zero vector (1536 dims for ada-002)
            return [0.0] * 1536
    
    async def ai_invoke(
        self,
        inputQueries: List[Union[dict, BaseMessage, str]],
        maxTokens: int = 1000,
        temperature: float = 0.1,
        tools: List[Any] = None,
        structured_output: Optional[BaseModel] = None,
        **kwargs
    ) -> Any:
        """
        Invoke the AI model with messages and optional tools
        """
        try:
            # Convert messages
            messages = self._convert_messages(inputQueries)
            
            # Prepare request parameters
            params = {
                "model": self.model_name,
                "messages": messages,
                "max_tokens": maxTokens or self.max_tokens,
                "temperature": temperature or self.temperature,
            }
            
            # Handle structured output
            if structured_output:
                response_format = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": structured_output.__name__,
                        "schema": structured_output.model_json_schema()
                    }
                }
                params["response_format"] = response_format
            
            # Handle tools
            tool_schemas = []
            if tools:
                for tool in tools:
                    if hasattr(tool, 'args_schema'):
                        # LangChain tool
                        schema = tool.args_schema.model_json_schema()
                        tool_schemas.append({
                            "type": "function",
                            "function": {
                                "name": tool.name,
                                "description": tool.description,
                                "parameters": schema
                            }
                        })
                    elif callable(tool):
                        # Direct function
                        tool_schemas.append(tool)
                
                if tool_schemas:
                    params["tools"] = tool_schemas
                    params["tool_choice"] = "auto"
            
            # Make API call
            response = await self.client.chat.completions.create(**params)
            
            # Parse response
            message = response.choices[0].message
            
            # Create response object
            class LLMResponse:
                def __init__(self, content, tool_calls=None):
                    self.content = content
                    self.tool_calls = tool_calls or []
            
            tool_calls = []
            if hasattr(message, 'tool_calls') and message.tool_calls:
                for tool_call in message.tool_calls:
                    tool_calls.append({
                        "id": tool_call.id,
                        "name": tool_call.function.name,
                        "args": json.loads(tool_call.function.arguments)
                    })
            
            # If structured output, parse JSON
            if structured_output and message.content:
                try:
                    data = json.loads(message.content)
                    return structured_output(**data)
                except:
                    return message.content
            
            return LLMResponse(message.content, tool_calls)
            
        except Exception as e:
            print(f"⚠️ AI Invoke error: {e}")
            import traceback
            traceback.print_exc()
            raise e