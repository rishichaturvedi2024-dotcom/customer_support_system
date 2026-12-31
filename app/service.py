"""Conversations: one place that combines the workflow with the database."""

import threading
from collections import defaultdict

from langchain_core.messages import AIMessage, HumanMessage

from app import replies
from app.nodes import file_request
from app.store import Store


class SupportService:
    def __init__(self, graph, store: Store):
        self.graph = graph
        self.store = store
        # Messages in one conversation are handled in order; others are not held up.
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

    @staticmethod
    def _config(conversation_id: str) -> dict:
        return {"configurable": {"thread_id": conversation_id}}

    def ask(self, conversation_id: str, message: str) -> dict:
        with self._locks[conversation_id]:
            state = self.graph.invoke({"messages": [HumanMessage(message)]}, self._config(conversation_id))
        return {
            "reply": state["messages"][-1].text,
            "intent": state["intent"],
            "action": state["action"],
            "offer_request": state["offer_request"],
            "sources": state["sources"],
            "blocked": state["blocked"],
        }

    def request(self, conversation_id: str, action: str) -> str:
        """File a request the customer chose from the buttons."""
        config = self._config(conversation_id)
        with self._locks[conversation_id]:
            messages = self.graph.get_state(config).values.get("messages", [])
            said = [m.text for m in messages if isinstance(m, HumanMessage)]
            reply = file_request(self.store, conversation_id, action, said[-1] if said else "(no message)")
            update = {"messages": [AIMessage(reply)], "offer_request": False}
            self.graph.update_state(config, update, as_node="request_action")
        return reply

    def decide(self, request_id: int, approved: bool, note: str = "") -> dict | None:
        """Record a supervisor's decision and tell the customer."""
        request = self.store.decide(request_id, approved, note)
        if request:
            conversation_id = request["conversation_id"]
            text = replies.decision(request, self.store.customer_for(conversation_id).period_ends)
            with self._locks[conversation_id]:
                self.graph.update_state(
                    self._config(conversation_id), {"messages": [AIMessage(text)]}, as_node="request_action"
                )
        return request

    def conversation(self, conversation_id: str) -> dict:
        customer = self.store.customer_for(conversation_id)
        state = self.graph.get_state(self._config(conversation_id)).values
        messages = state.get("messages", [])
        return {
            "offer_request": state.get("offer_request", False),
            "customer": {
                "name": customer.name,
                "plan": customer.plan,
                "billing": customer.billing,
                "price": customer.price,
                "status": customer.status,
                "period_ends": customer.period_ends.isoformat(),
            },
            "messages": [
                {
                    "from": "customer" if isinstance(m, HumanMessage) else "assistant",
                    "text": m.text,
                    "sources": getattr(m, "response_metadata", {}).get("sources", []),
                }
                for m in messages
            ],
            "requests": [
                {k: r[k] for k in ("id", "action", "status", "amount", "created_at")}
                for r in self.store.requests(conversation_id)
            ],
        }
