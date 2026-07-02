import logging

from fastapi import FastAPI, HTTPException

from app.catalog import load_catalog
from app.orchestrator import handle_chat
from app.retrieval import CatalogIndex
from app.schemas import ChatRequest, ChatResponse, HealthResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("shl_recommender")

app = FastAPI(title="SHL Assessment Recommender", version="1.0.0")

_catalog = load_catalog()
_index = CatalogIndex(_catalog)
logger.info("Loaded %d assessments into the catalog index", len(_catalog))


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")
    try:
        return handle_chat(request.messages, _index)
    except Exception:  # noqa: BLE001
        logger.exception("Unhandled error in /chat")
        # Never let an unhandled exception break schema compliance.
        return ChatResponse(
            reply="Something went wrong on my end -- could you try rephrasing that?",
            recommendations=[],
            end_of_conversation=False,
        )
