"""Part F: the web API. API docs are generated automatically at /docs."""
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import config
from agent import CareAgent

app = FastAPI(title="Swiggy Care Co-pilot (student project)")
agent = CareAgent()


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=500)


@app.get("/")
def home():
    return FileResponse(config.ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(request: ChatRequest):
    return agent.chat(request.session_id, request.message)


@app.get("/sample-order")
def sample_order():
    return {"order_id": str(agent.predictor.orders["order_id"].sample(1).iloc[0])}
