import app.config  # noqa: F401

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.llm import LLMError
from app.qa import Assistant
from app.retrieve import Retriever
from app.validate import InvalidOutput

state: dict = {}


@asynccontextmanager
async def lifespan(_app):
    state["assistant"] = Assistant(Retriever(os.environ.get("POLICIES_DIR") or "policies"))
    yield


app = FastAPI(lifespan=lifespan)


class AskRequest(BaseModel):
    question: str


@app.exception_handler(RequestValidationError)
async def bad_request(_req: Request, _exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": "question is required and must be a string"})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: AskRequest):  # plain def: FastAPI runs blocking work in a thread pool
    q = body.question
    if not q.strip():
        return JSONResponse(status_code=422, content={"error": "question must not be empty"})
    if len(q) > 1000:
        return JSONResponse(status_code=422, content={"error": "question must be at most 1000 characters"})
    try:
        return state["assistant"].ask(q)
    except (LLMError, InvalidOutput) as e:
        return JSONResponse(status_code=500, content={"error": str(e)[:200]})
    except Exception:
        return JSONResponse(status_code=500, content={"error": "internal error"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT") or 8000))
