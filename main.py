# main.py
import asyncio
import uuid
from state import ChatState
from graph_builder import ChatGraphBuilder
from langchain_core.messages import HumanMessage

async def main():
    """Main entry point for the chatbot"""
    
    # Build the graph
    builder = ChatGraphBuilder()
    graph = builder.build()
    
    # Create initial state
    room_id = str(uuid.uuid4())
    owner_id = "demo_owner"
    
    state = ChatState(
        room_id=room_id,
        owner_id=owner_id,
        user_prompt="من از سایت ساز شما استفاده کردم و راضی بودم",
        sender_id="user_123",
        model="rag",
        is_asr=False,
        messages=[
            HumanMessage(content="من از سایت ساز شما استفاده کردم و راضی بودم")
        ]
    )
    
    # Run the graph
    print("🚀 Starting chat...")
    print("=" * 50)
    
    try:
        final_state = await graph.ainvoke(state)
        print("✅ Chat completed!")
        print("=" * 50)
        print("📝 Response:", final_state.llm_response)
        print("🛠️ Tool calls:", final_state.tool_calls)
        print("=" * 50)
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())