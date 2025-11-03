from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests

app = FastAPI()

# Allow all origins for dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    prompt: str
    model: str = "llama2"

@app.get("/")
def home():
    return {"message": "Backend is running"}

@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        ollama_url = "http://localhost:11434/api/chat"
        payload = {
            "model": request.model,
            "messages": [{"role": "user", "content": request.prompt}],
            "stream": False
        }

        response = requests.post(ollama_url, json=payload)
        response.raise_for_status()

        # Extract and return only the assistant message
        data = response.json()
        message_content = data.get("message", {}).get("content", "")
        return {"response": message_content}

    except Exception as e:
        return {"error": str(e)}
