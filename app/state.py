"""State that flows through the LangGraph workflow, saved after every step."""

from typing import Annotated, Literal, TypedDict, get_args

from langgraph.graph.message import add_messages

Intent = Literal["Sales", "Technical", "Billing", "Account", "Memory"]
Action = Literal["none", "refund", "cancel", "close_account", "other"]
INTENTS = get_args(Intent)


class SupportState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    intent: Intent
    action: Action        # what the customer wants done; "none" for a question
    offer_request: bool   # show request buttons, because the two detectors disagreed
    sources: list[str]    # e.g. ["policy.txt > Refund Policy"]
    blocked: list[str]    # why a drafted reply was withheld
