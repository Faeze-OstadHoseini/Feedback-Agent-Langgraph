# database/setting_helper.py
from typing import Optional
import os

class SettingHelper:
    """Helper for retrieval settings"""
    
    def __init__(self):
        self.rag_size = int(os.getenv("RAG_SIZE", 10))
        self.rag_rate = int(os.getenv("RAG_RATE", 70))
    
    def getSettings(self):
        """Get current settings"""
        return self