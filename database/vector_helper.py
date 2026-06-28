# database/vector_helper.py
from typing import List, Dict, Any, Optional
import json
import os

class VectorHelper:
    """
    Helper for vector database operations (Mock implementation)
    """
    
    def __init__(self, db_path: str = "./data/vectors.json"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        # Initialize empty storage
        if not os.path.exists(db_path):
            with open(db_path, "w") as f:
                json.dump({"files": [], "chunks": []}, f)
    
    def getFilesByOwner(self, owner_id: str) -> List[Dict[str, Any]]:
        """Get all files for an owner"""
        try:
            with open(self.db_path, "r") as f:
                data = json.load(f)
            return [f for f in data.get("files", []) if f.get("owner_id") == owner_id]
        except:
            return []
    
    def getEmbeddings(self, file_id: str) -> List[Dict[str, Any]]:
        """Get all chunks for a file"""
        try:
            with open(self.db_path, "r") as f:
                data = json.load(f)
            return [c for c in data.get("chunks", []) if c.get("file_id") == file_id]
        except:
            return []
    
    def l2distance(self, query_embedding: List[float], limit: int, file_ids: List[str]) -> List:
        """L2 distance search (Mock)"""
        # Mock implementation - return empty results
        return []
    
    def cosine_similarity(self, query_embedding: List[float], limit: int, file_ids: List[str]) -> List:
        """Cosine similarity search (Mock)"""
        # Mock implementation - return empty results
        return []