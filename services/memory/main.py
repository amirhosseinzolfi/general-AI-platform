import os
import redis
import json
from fastapi import FastAPI
from dotenv import load_dotenv
from mem0 import Memory
from .schemas import MemoryRecord, MemoryResponse
from typing import List

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI()

# Initialize mem0
config = {
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": os.getenv("QDRANT_HOST", "localhost"),
            "port": 6333,
        }
    },
    "llm": {
        "provider": "google",
        "config": {
            "model": "gemini-pro",
            "apiKey": os.getenv("GOOGLE_API_KEY"),
        }
    },
}
mem0_memory = Memory.from_config(config)

# Initialize Redis client
redis_client = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", 6379)),
    db=0
)

@app.post("/memory")
async def add_memory(record: MemoryRecord):
    # Add to long-term memory with mem0
    mem0_memory.add(
        [{"role": record.role, "content": record.content}],
        user_id=record.user_id
    )

    # Add to short-term session history in Redis
    session_key = f"session:{record.session_id}"
    redis_client.lpush(session_key, json.dumps({"role": record.role, "content": record.content}))

    return {"status": "success"}

@app.get("/memory/{user_id}/{session_id}", response_model=MemoryResponse)
async def get_memory(user_id: str, session_id: str):
    # Get short-term history from Redis and reverse it
    session_key = f"session:{session_id}"
    session_history = [json.loads(m.decode('utf-8')) for m in redis_client.lrange(session_key, 0, -1)]
    session_history.reverse()

    # Get long-term history from mem0
    long_term_history = mem0_memory.history(user_id=user_id)

    # Create a set of identifiers for the session history to avoid duplicates
    session_history_ids = {f"{m['role']}:{m['content']}" for m in session_history}

    # Merge histories, prioritizing session history
    merged_history = list(session_history)
    for mem in long_term_history:
        if f"{mem['role']}:{mem['content']}" not in session_history_ids:
            merged_history.append(mem)

    return MemoryResponse(history=merged_history)

@app.get("/search/{user_id}", response_model=MemoryResponse)
async def search_memory(user_id: str, query: str):
    # Search for relevant memories
    results = mem0_memory.search(user_id=user_id, query=query)

    # Format the results
    history = [{"role": "system", "content": r["memory"]} for r in results]

    return MemoryResponse(history=history)
