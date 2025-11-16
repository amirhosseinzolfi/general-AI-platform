import os
import httpx
from fastapi import FastAPI, Request, Response
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI()

# Get the Chat Service URL from environment variables
CHAT_SERVICE_URL = os.getenv("CHAT_SERVICE_URL")

@app.post("/chat")
async def chat(request: Request):
    async with httpx.AsyncClient() as client:
        # Get the headers from the incoming request
        headers = {
            "user_id": request.headers.get("user_id"),
            "session_id": request.headers.get("session_id"),
            "Content-Type": "application/json"
        }
        # Get the body from the incoming request
        body = await request.json()

        # Make the request to the chat service
        response = await client.post(f"{CHAT_SERVICE_URL}/chat", json=body, headers=headers)

        # Return the response from the chat service
        return Response(content=response.content, status_code=response.status_code, media_type=response.headers['content-type'])

@app.get("/")
async def root():
    return {"message": "Welcome to the Global Integrated AI Platform"}
