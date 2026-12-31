"""HTTP API and web pages. Start with: python main.py"""

import logging
import secrets
import threading
from pathlib import Path
from typing import Literal

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import Settings
from app.graph import create_graph
from app.service import SupportService
from app.store import Store

log = logging.getLogger(__name__)
WEB = Path(__file__).resolve().parent.parent / "web"


class NewConversation(BaseModel):
    customer_id: str = Field(max_length=50)


class Message(BaseModel):
    message: str = Field(min_length=1, max_length=4000, pattern=r"\S")


class Request(BaseModel):
    action: Literal["refund", "cancel", "close_account", "other"]


class Decision(BaseModel):
    approved: bool
    note: str = Field(default="", max_length=500)


def create_api(settings: Settings, store: Store, service: SupportService | None = None) -> FastAPI:
    api = FastAPI(title="Customer support assistant")
    holder = {"service": service}
    starting = threading.Lock()

    def get_service() -> SupportService:
        # Built on first use, so the app starts, and can recover, while Ollama is down.
        with starting:
            if holder["service"] is None:
                try:
                    holder["service"] = SupportService(create_graph(settings, store), store)
                except Exception as error:
                    raise model_unavailable(error)
            return holder["service"]

    def model_unavailable(error: Exception) -> HTTPException:
        log.exception("The language model could not be used", exc_info=error)
        return HTTPException(503, "The assistant is unavailable right now. Please try again shortly.")

    def customer_only(conversation_id: str, x_conversation_token: str = Header(default="")) -> str:
        if not store.owns(conversation_id, x_conversation_token):
            raise HTTPException(403, "This conversation belongs to someone else, or does not exist")
        return conversation_id

    def supervisor_only(x_supervisor_key: str = Header(default="")) -> None:
        if not settings.supervisor_key:
            raise HTTPException(503, "Approvals are disabled: set SUPPORT_SUPERVISOR_KEY")
        if not secrets.compare_digest(x_supervisor_key.encode(), settings.supervisor_key.encode()):
            raise HTTPException(401, "That supervisor key is not correct")

    @api.get("/api/health")
    def health():
        """Report whether Ollama is reachable and both models are installed."""
        try:
            tags = httpx.get(f"{settings.ollama_url}/api/tags", timeout=3).raise_for_status().json()
        except (httpx.HTTPError, ValueError):
            return {"ready": False, "problem": "Ollama is not running. Start it with: ollama serve"}
        installed = {m["name"] for m in tags["models"]} | {m["name"].split(":")[0] for m in tags["models"]}
        missing = [m for m in (settings.llm_model, settings.embed_model) if m not in installed]
        if missing:
            return {"ready": False, "problem": "Missing model. Run: " + " && ".join(f"ollama pull {m}" for m in missing)}
        return {"ready": True, "problem": ""}

    @api.get("/api/customers")
    def customers():
        return [{"id": c.id, "name": c.name, "plan": c.plan, "billing": c.billing} for c in store.customers()]

    @api.post("/api/conversations", status_code=201)
    def start(body: NewConversation):
        try:
            conversation_id, token = store.start_conversation(body.customer_id)
        except KeyError:
            raise HTTPException(404, "No such customer")
        return {"conversation_id": conversation_id, "token": token}

    @api.get("/api/conversations/{conversation_id}")
    def read(conversation_id: str = Depends(customer_only)):
        return get_service().conversation(conversation_id)

    @api.post("/api/conversations/{conversation_id}/messages")
    def send(body: Message, conversation_id: str = Depends(customer_only)):
        current = get_service()
        try:
            return current.ask(conversation_id, body.message.strip())
        except (httpx.HTTPError, ConnectionError) as error:
            raise model_unavailable(error)

    @api.post("/api/conversations/{conversation_id}/requests", status_code=201)
    def make_request(body: Request, conversation_id: str = Depends(customer_only)):
        return {"reply": get_service().request(conversation_id, body.action)}

    @api.get("/api/requests", dependencies=[Depends(supervisor_only)])
    def requests():
        return store.requests()

    @api.post("/api/requests/{request_id}", dependencies=[Depends(supervisor_only)])
    def decide(request_id: int, body: Decision):
        request = get_service().decide(request_id, body.approved, body.note)
        if request is None:
            raise HTTPException(409, "This request has already been decided, or does not exist")
        return request

    @api.get("/", include_in_schema=False)
    def customer_page():
        return FileResponse(WEB / "index.html")

    @api.get("/supervisor", include_in_schema=False)
    def supervisor_page():
        return FileResponse(WEB / "supervisor.html")

    api.mount("/static", StaticFiles(directory=WEB), name="static")
    return api
