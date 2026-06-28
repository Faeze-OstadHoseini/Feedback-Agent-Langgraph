# database/chat_helper.py
import json
import os
from typing import Dict, Any
import uuid

class ChatHelper:
    """Helper for chat operations"""
    
    def __init__(self, db_path: str = "./data/chats.json"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        if not os.path.exists(db_path):
            with open(db_path, "w") as f:
                json.dump({"chats": []}, f)
    
    def updateName(self, room_id: str, name: str) -> None:
        """Update chat room name"""
        try:
            with open(self.db_path, "r") as f:
                data = json.load(f)
            
            for chat in data.get("chats", []):
                if chat.get("id") == room_id:
                    chat["name"] = name
                    break
            
            with open(self.db_path, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"⚠️ Failed to update chat name: {e}")
    
    def getChat(self, room_id: str) -> Dict[str, Any]:
        """Get chat by room_id"""
        try:
            with open(self.db_path, "r") as f:
                data = json.load(f)
            
            for chat in data.get("chats", []):
                if chat.get("id") == room_id:
                    return chat
        except:
            pass
        return {}
    
    def createChat(self, room_id: str, name: str = "") -> Dict[str, Any]:
        """Create new chat room"""
        try:
            with open(self.db_path, "r") as f:
                data = json.load(f)
            
            new_chat = {
                "id": room_id or str(uuid.uuid4()),
                "name": name or "New Chat",
                "created_at": str(uuid.uuid4())
            }
            
            data.get("chats", []).append(new_chat)
            
            with open(self.db_path, "w") as f:
                json.dump(data, f, indent=2)
            
            return new_chat
        except:
            return {"id": room_id, "name": name}