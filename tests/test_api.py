import httpx
import pytest
from fastapi.testclient import TestClient

from app import api as api_module
from app.api import create_api
from app.config import Settings
from tests.conftest import FakeLLM

SUPERVISOR = {"X-Supervisor-Key": "secret"}


@pytest.fixture
def llm():
    return FakeLLM("Billing", replies=["Done talking."])


@pytest.fixture
def client(make_service, store, llm):
    return TestClient(create_api(Settings(supervisor_key="secret"), store, make_service(llm)))


@pytest.fixture
def talk(client):
    """Open a conversation and return a function that sends messages to it."""
    created = client.post("/api/conversations", json={"customer_id": "asha"}).json()
    path = f"/api/conversations/{created['conversation_id']}"
    headers = {"X-Conversation-Token": created["token"]}

    def send(message):
        return client.post(f"{path}/messages", headers=headers, json={"message": message})

    send.path, send.headers = path, headers
    return send


def test_request_from_chat_to_decision(client, talk, llm):
    llm.route["action"] = "refund"
    assert "supervisor" in talk("I want my money back").json()["reply"]
    [request] = client.get("/api/requests", headers=SUPERVISOR).json()
    decide = lambda: client.post(f"/api/requests/{request['id']}", headers=SUPERVISOR, json={"approved": True})  # noqa: E731
    assert decide().status_code == 200
    assert decide().status_code == 409
    seen = client.get(talk.path, headers=talk.headers).json()
    assert seen["requests"][0]["status"] == "approved"
    assert "$19.00" in seen["messages"][-1]["text"]


def test_conversation_needs_its_own_token(client, talk):
    other = client.post("/api/conversations", json={"customer_id": "dev"}).json()
    for headers in ({}, {"X-Conversation-Token": other["token"]}):
        assert client.get(talk.path, headers=headers).status_code == 403
        assert client.post(f"{talk.path}/messages", headers=headers, json={"message": "hi"}).status_code == 403


def test_customer_can_file_a_request_directly(client, talk):
    url = f"{talk.path}/requests"
    assert client.post(url, headers=talk.headers, json={"action": "cancel"}).status_code == 201
    assert client.post(url, headers=talk.headers, json={"action": "free_money"}).status_code == 422
    assert client.post(url, json={"action": "cancel"}).status_code == 403
    assert len(client.get("/api/requests", headers=SUPERVISOR).json()) == 1


@pytest.mark.parametrize("headers", [{}, {"X-Supervisor-Key": "wrong"}])
def test_customers_cannot_decide_requests(client, talk, llm, headers):
    llm.route["action"] = "refund"
    talk("I want my money back")
    assert client.get("/api/requests", headers=headers).status_code == 401
    assert client.post("/api/requests/1", headers=headers, json={"approved": True}).status_code == 401


def test_approvals_are_disabled_without_a_key(store, make_service, llm):
    client = TestClient(create_api(Settings(supervisor_key=""), store, make_service(llm)))
    assert client.get("/api/requests", headers=SUPERVISOR).status_code == 503


@pytest.mark.parametrize("message", ["", "   ", "x" * 4001])
def test_bad_messages_are_rejected(talk, message):
    assert talk(message).status_code == 422


def test_model_failure_is_reported_and_recovered_from(talk, llm):
    working, llm.invoke = llm.invoke, lambda messages: (_ for _ in ()).throw(httpx.ConnectError("down"))
    assert talk("What plans do you offer?").status_code == 503
    llm.invoke = working
    assert talk("What plans do you offer?").status_code == 200


def test_app_starts_without_ollama_and_recovers(store, make_service, llm, monkeypatch):
    def unavailable(*_):
        raise ConnectionError("Ollama is not running")

    client = TestClient(create_api(Settings(supervisor_key="secret"), store))
    created = client.post("/api/conversations", json={"customer_id": "asha"}).json()
    path, headers = f"/api/conversations/{created['conversation_id']}", {"X-Conversation-Token": created["token"]}
    monkeypatch.setattr(api_module, "create_graph", unavailable)
    assert client.get(path, headers=headers).status_code == 503
    monkeypatch.setattr(api_module, "create_graph", lambda *_: make_service(llm).graph)
    assert client.get(path, headers=headers).status_code == 200


def tags(*names):
    request = httpx.Request("GET", "http://ollama")
    return lambda *a, **k: httpx.Response(200, json={"models": [{"name": n} for n in names]}, request=request)


@pytest.mark.parametrize(
    "models, ready", [(("llama3:latest", "nomic-embed-text:latest"), True), (("llama3:latest",), False), ((), False)]
)
def test_health_names_missing_models(client, monkeypatch, models, ready):
    monkeypatch.setattr(httpx, "get", tags(*models))
    body = client.get("/api/health").json()
    assert body["ready"] is ready
    assert ready or "ollama pull nomic-embed-text" in body["problem"]


def test_pages_are_served(client):
    for path in ("/", "/supervisor", "/static/style.css", "/static/customer.js"):
        assert client.get(path).status_code == 200
