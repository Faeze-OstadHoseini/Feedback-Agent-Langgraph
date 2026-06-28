from pydantic import BaseModel, Field
from typing import List
from ..models import ChatGPT

class PreprocessorOutput(BaseModel):
    normalized_query: str = Field(description="Query after normalization in the same language as input")
    corrected_spelling: str = Field(description="Query after spelling correction in the same language as input")
    detected_intent: str = Field(description="Main intent in English")
    intent_confidence: float = Field(ge=0.0, le=1.0)
    extracted_entities: List[str] = Field(default_factory=list, description="List of named entities in the same language as input")
    expanded_queries: List[str] = Field(default_factory=list, description="Alternative queries in the same language as input")

class Preprocessor:
    def __init__(self, model: ChatGPT = ChatGPT()):
        self.model = model
        self.chunk_size = 150
        self.chunk_overlap = 20
    
    async def process_query(self, query: str) -> PreprocessorOutput:
        """Process user query and return structured preprocessing results"""
        query_len = len(query)
        tolerance = 10
        
        if query_len < self.chunk_size - tolerance:
            mode = "soft_expand"
            length_instruction = f"Expand query from {query_len} to ~{self.chunk_size} chars"
        elif query_len > self.chunk_size + tolerance:
            mode = "soft_compress" 
            length_instruction = f"Compress query from {query_len} to ~{self.chunk_size} chars"
        else:
            mode = "normalize_only"
            length_instruction = f"Query length {query_len} is suitable"

        system_prompt = f"""
        You are a professional query pre-processor for a RAG system.

        **LANGUAGE RULES:**
        - All output fields except detected_intent MUST be in the SAME LANGUAGE as input
        - detected_intent always in English

        **Length handling:** {length_instruction}

        **Intent classification:** Choose from: search, ticket_booking, faq, chit_chat, appointment_booking
        """

        try:
            result = await self.model.ai_invoke(
                inputQueries=[
                    {"type": "system", "content": system_prompt},
                    {"type": "human", "content": query}
                ],
                maxTokens=1000,
                temperature=0.1,
                structured_output=PreprocessorOutput
            )
            return result
        except Exception as e:
            print(f"Preprocessor error: {e}")
            # Fallback
            return PreprocessorOutput(
                normalized_query=query,
                corrected_spelling=query,
                detected_intent="search",
                intent_confidence=0.5,
                extracted_entities=[],
                expanded_queries=[query]
            )