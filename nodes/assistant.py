from typing import Dict, Any, List
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from .base import BaseNode
from ..state import ChatState
from ..utils import Preprocessor, Retriever, TopicManager
from ..tools import ToolRegistry, tool_registry


class AssistantNode(BaseNode):
    """Single-stage assistant with proper tool binding"""
    
    def __init__(self,
                 preprocessor: Preprocessor = Preprocessor(), 
                 retriever: Retriever = Retriever(), 
                 topic_manager: TopicManager = TopicManager(),
                 tool_registry: ToolRegistry = tool_registry):
        
        super().__init__("assistant")
        self.preprocessor = preprocessor
        self.retriever = retriever
        self.topic_manager = topic_manager
        self.tool_registry = tool_registry
        
        self.system_prompt = """
You are a helpful feedback collection agent. Follow these rules STRICTLY:

1. FIRST: Provide a brief, helpful response to the user
2. THEN: If user mentions using our services or gives feedback, use the customer_feedback_survey tool
3. CRITICAL: Use ONLY the tool calling system - NEVER write JSON in your response
4. NEVER include code blocks, JSON, or any structured data in your response
5. Your response should be natural Persian text only

When to use customer_feedback_survey tool:
- User mentions using our services/products (سایت ساز, لوگو, etc.)
- User expresses satisfaction/dissatisfaction 
- User shares experience with our platform

IMPORTANT: 
- Call the tool directly using the function calling system
- Do NOT write JSON under any circumstances
- Your response should be clean text that the user can read naturally

Examples:
USER: "من از سایت ساز شما استفاده کردم"
→ "متشکرم از استفاده از خدمات ما! اجازه دهید بازخورد شما را ثبت کنم." + USE TOOL

USER: "لوگوتون رو دوست دارم"
→ "خوشحالم که طراحی لوگو رو پسندیدید! اجازه دهید نظرات شما را ذخیره کنم." + USE TOOL
"""

    async def execute(self, state: ChatState) -> Dict[str, Any]:
        """Single-stage execution with tool binding"""
        try:
            print(f"🔍 Starting AssistantNode with user_prompt: {state.user_prompt}")
            
            # Preprocess and retrieve context
            preprocessed = await self.preprocessor.process_query(state.user_prompt)

            # generate topic if needed
            print("___________________History_________________")
            print(state.messages)
            print("___________________________________________")
            await self.topic_manager.generate_topic_if_needed(state.messages, state.user_prompt, state.room_id)

            query_embedding = await self.model.embedQuery(preprocessed.normalized_query or state.user_prompt)
            
            relevant_chunks = await self.retriever.retrieve_relevant_chunks(
                owner_id=state.owner_id,
                query=preprocessed.normalized_query or state.user_prompt,
                query_embedding=query_embedding
            )
            
            # Build and execute final query
            final_query = await self._build_final_query(state, preprocessed, relevant_chunks["relevant_chunks"])
            messages = await self._build_messages(state, final_query)
            
            # Get tools and bind them to model
            tools = self.tool_registry.get_tools_list() if self.tool_registry else []

            print(f"🔧 Binding {len(tools)} tools to model")
            print(f"📋 Tool names: {[tool.name for tool in tools]}")
            
            llm_response = await self.model.ai_invoke(
                inputQueries=messages,
                maxTokens=1000,
                temperature=0.1,
                tools=tools
            )
            
            return await self._process_llm_response_with_tools(llm_response, state)
                
        except Exception as e:
            print(f"Assistant node error: {e}")
            import traceback
            traceback.print_exc()
            return await self._handle_error(state)

    async def _process_llm_response_with_tools(self, llm_response: Any, state: ChatState) -> Dict[str, Any]:
        """Process LLM response with tool calls"""
        response_content = getattr(llm_response, 'content', '')
        tool_calls = getattr(llm_response, 'tool_calls', [])
        
        print("✅ LLM Response received")
        print(f"📝 Content: {response_content}")
        print(f"🛠️ Tool calls: {tool_calls}")
        
        # Ensure tool_calls is always a list (not None)
        if tool_calls is None:
            tool_calls = []
            print("🔄 Converted None tool_calls to empty list")
        
        # Create AI message - tool_calls must be a list
        ai_message = AIMessage(
            content=response_content, 
            tool_calls=tool_calls  # This should now be a proper list
        )
        
        print(f"🎯 Final tool_calls count: {len(tool_calls)}")
        print(f"🚦 Requires next step: {bool(tool_calls)}")
        
        return {
            "messages": [ai_message],
            "llm_response": response_content,
            "tool_calls": tool_calls,
            "requires_next_step": bool(tool_calls)
        }

    async def _build_final_query(self, state: ChatState, preprocessed, relevant_chunks: List) -> str:
        """Build final query with retrieved context"""
        base_query = preprocessed.normalized_query or state.user_prompt
        
        # Build context from retrieved chunks
        final_contents = [chunk.get('content', '') for chunk in relevant_chunks[:5] if chunk.get('content')]
        
        retrieved_context = "[Retrieved Information]\n"
        for idx, content in enumerate(final_contents, start=1):
            retrieved_context += f"info-{idx}: {content}\n"
        retrieved_context += f"number of Retrieved information: {len(final_contents)}\n[/Retrieved Information]\n"
        
        llm_query = f"""
        [User Input]
        {base_query}
        [/User Input]
    
        {retrieved_context}
        
        [COT]
        Step 1: Understand the user's message
        Step 2: Check if they mention using our services or giving feedback
        Step 3: If yes, use customer_feedback_survey tool with appropriate parameters
        Step 4: Provide helpful response acknowledging their message
        [/COT]

        [Output Format]
        - First: Respond naturally to the user
        - Then: If appropriate, use the customer_feedback_survey tool
        [/Output Format]
        """
        
        return llm_query

    async def _build_messages(self, state: ChatState, final_query: str) -> List:
        """Build messages with system prompt and conversation history"""
        messages = [SystemMessage(content=self.system_prompt)]
        
        # Add conversation history (excluding system messages)
        if state.messages:
            filtered_messages = [msg for msg in state.messages[:-1] if not isinstance(msg, SystemMessage)]
            messages.extend(filtered_messages)
        
        messages.append(HumanMessage(content=final_query))
        return messages

    async def _handle_error(self, state: ChatState) -> Dict[str, Any]:
        """Handle errors gracefully"""
        error_message = "متاسفانه در پردازش درخواست شما خطایی رخ داده است. لطفا مجددا تلاش کنید."
        
        return {
            "messages": [AIMessage(content=error_message)],
            "llm_response": error_message,
            "tool_calls": [],
            "requires_next_step": False
        }