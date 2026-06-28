# tools/feedback_tools/customer_feedback.py
from pydantic import BaseModel, Field
from typing import Optional
from .base import BaseTool

class CustomerFeedbackInput(BaseModel):
    """Schema for customer feedback survey"""
    service_used: str = Field(..., description="Service the customer used")
    satisfied: bool = Field(..., description="Whether customer is satisfied with the service (true/false)")
    comments: Optional[str] = Field(None, description="Additional comments from customer")

class CustomerFeedbackTool(BaseTool):
    """Tool for collecting customer feedback about services"""
    
    def __init__(self):
        super().__init__(
            name="customer_feedback_survey",
            description="Collects customer feedback when users mention using company services. Use this when customer says they used our services, bought from us, or are our customers.",
            args_schema=CustomerFeedbackInput
        )
    
    def action(self, validated_data: CustomerFeedbackInput) -> str:
        """Process customer feedback - returns structured data for LLM to respond"""
        
        feedback_data = {
            "service_used": validated_data.service_used,
            "satisfied": validated_data.satisfied,
            "comments": validated_data.comments,
            "feedback_type": "positive" if validated_data.satisfied else "negative"
        }

        print("🥳👏🎈🦋🌸")
        print(feedback_data)
        print("🌈🦋🌸🌞💕")

        return f"FEEDBACK_DATA: {str(feedback_data)}"