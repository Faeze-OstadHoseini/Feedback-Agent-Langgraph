# utils/token_counter.py
from tiktoken import encoding_for_model
from typing import Dict, Any

class TokenCounter:
    """
    Utility class for token counting operations
    """
    
    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.encoder = encoding_for_model(model_name)
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text
        
        Args:
            text: Input text
            
        Returns:
            Number of tokens
        """
        if not text:
            return 0
        return len(self.encoder.encode(text))
    
    def count_message_tokens(self, messages: list) -> int:
        """
        Count tokens in a list of messages
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Total number of tokens
        """
        total_tokens = 0
        for message in messages:
            if isinstance(message, dict) and 'content' in message:
                total_tokens += self.count_tokens(message['content'])
            elif hasattr(message, 'content'):
                total_tokens += self.count_tokens(message.content)
        return total_tokens
    
    def calculate_usage(self, prompt: str, completion: str = "") -> Dict[str, int]:
        """
        Calculate token usage for prompt and completion
        
        Args:
            prompt: Input prompt text
            completion: LLM response text
            
        Returns:
            Dictionary with token counts
        """
        prompt_tokens = self.count_tokens(prompt)
        completion_tokens = self.count_tokens(completion)
        total_tokens = prompt_tokens + completion_tokens
        
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens
        }