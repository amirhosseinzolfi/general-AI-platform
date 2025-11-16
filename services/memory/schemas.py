from pydantic import BaseModel
from typing import List, Dict

class MemoryRecord(BaseModel):
    user_id: str
    session_id: str
    role: str
    content: str

class MemoryResponse(BaseModel):
    history: List[Dict]
