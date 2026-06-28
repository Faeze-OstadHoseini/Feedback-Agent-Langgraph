from typing import List
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field
from ..models import ChatGPT
from database import ChatHelper


class TopicOutput(BaseModel):
    topic: str = Field(description="a maximum 3-word chat title.")


class TopicManager:
    def __init__(self, model: ChatGPT = ChatGPT()):
        self.model = model
        self.chat_helper = ChatHelper()
    
    async def generate_topic_if_needed(self, message_history: List[BaseMessage], user_prompt: str, room_id: str) -> bool:
        """Generate topic if message count is low, return True if generated"""
        if len(message_history) <= 4:
            system_prompt = "Generate a maximum 3-word chat title in the conversation's language."
            
            try:
                result = await self.model.ai_invoke(
                    inputQueries=[
                        {"type": "system", "content": system_prompt},
                        *message_history,
                        {"type": "human", "content": user_prompt}
                    ],
                    maxTokens=100,
                    temperature=0.1,
                    structured_output=TopicOutput
                )
                
                if result:
                    print()
                    self.chat_helper.updateName(roomId=room_id, name=result.topic)
                    return True
            except Exception as e:
                print(f"Topic generation error: {e}")
        
        return False