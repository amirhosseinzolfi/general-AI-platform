import os
import httpx
from fastapi import FastAPI, Header
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import AIMessage, HumanMessage, SystemMessage
from langchain.schema.runnable import RunnablePassthrough
from .schemas import Message
from typing import Optional

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI()

# Initialize the Gemini model
llm = ChatGoogleGenerativeAI(model="gemini-pro", google_api_key=os.getenv("GOOGLE_API_KEY"))

# Get the Memory Service URL from environment variables
MEMORY_SERVICE_URL = os.getenv("MEMORY_SERVICE_URL")

@app.post("/chat", response_model=Message)
async def chat(message: Message, user_id: Optional[str] = Header(None), session_id: Optional[str] = Header(None)):
    async with httpx.AsyncClient() as client:
        # Fetch session history from the Memory Service
        session_history = []
        if user_id and session_id:
            response = await client.get(f"{MEMORY_SERVICE_URL}/memory/{user_id}/{session_id}")
            if response.status_code == 200:
                history_data = response.json().get("history", [])
                for msg in history_data:
                    if msg['role'] == 'user':
                        session_history.append(HumanMessage(content=msg['content']))
                    elif msg['role'] == 'ai':
                        session_history.append(AIMessage(content=msg['content']))

        # Fetch relevant memories from the Memory Service
        relevant_memories = []
        if user_id:
            response = await client.get(f"{MEMORY_SERVICE_URL}/search/{user_id}", params={"query": message.content})
            if response.status_code == 200:
                memory_data = response.json().get("history", [])
                for msg in memory_data:
                    relevant_memories.append(SystemMessage(content=f"Relevant past conversation: {msg['content']}"))

        # Create a prompt template
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are a helpful assistant."),
            ] + relevant_memories + [
                MessagesPlaceholder(variable_name="history"),
                ("human", "{input}"),
            ]
        )

        # Create a chain using LCEL
        chain = (
            RunnablePassthrough.assign(history=lambda x: session_history)
            | prompt
            | llm
        )

        # Generate a response
        response = await chain.ainvoke({"input": message.content})
        ai_message = Message(role="ai", content=response.content)

        # Save the conversation to the Memory Service
        if user_id and session_id:
            await client.post(f"{MEMORY_SERVICE_URL}/memory", json={"user_id": user_id, "session_id": session_id, "role": "user", "content": message.content})
            await client.post(f"{MEMORY_SERVICE_URL}/memory", json={"user_id": user_id, "session_id": session_id, "role": "ai", "content": ai_message.content})

        return ai_message
