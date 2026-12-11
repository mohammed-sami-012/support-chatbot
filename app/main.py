from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.rag import retrieve as retrieval
from app.rag.answer import answer

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the embedding model and database once at startup,
    # so the first user request isn't slow.
    retrieval._get_model()
    retrieval._get_collection()
    yield


app = FastAPI(title="Support Chatbot", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    role: Literal["customer", "agent"] = "customer"
    region: str = "IN"
    as_of: Optional[date] = None  # for historical questions and time simulation


class Source(BaseModel):
    file: str
    version: int
    effective_date: str


class ChatResponse(BaseModel):
    status: str
    answer: str
    sources: list[Source] = []


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    result = answer(req.question.strip(), role=req.role,
                    region=req.region, as_of=req.as_of)
    return ChatResponse(status=result["status"], answer=result["answer"],
                        sources=result["sources"])