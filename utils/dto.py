# utils/dto.py
from pydantic import BaseModel
from typing import Optional, Any

class RetriverResult(BaseModel):
    """Result from retrieval operation"""
    id: str
    fileId: str
    content: str
    rate: float
    _data: Optional[Any] = None

    class Config:
        arbitrary_types_allowed = True