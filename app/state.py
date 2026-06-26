"""
state.py - State Definition for Customer Support Automation System

This module defines the SupportState TypedDict, which serves as the shared state
structure for the LangGraph workflow. All nodes in the graph read from and write to
this state object as messages flow through the pipeline.

State Fields:
    - messages: Conversation history (uses LangGraph's add_messages reducer to
      automatically append new messages instead of overwriting).
    - intent: The classified department intent (Sales, Technical, Billing, Account, Memory).
    - requires_approval: Boolean flag indicating if the request is high-risk and needs
      human supervisor approval before proceeding.
    - context: Retrieved RAG context from the knowledge base documents.
    - department_response: The initial response drafted by the specialized department agent.
    - final_response: The polished response refined by the Supervisor agent.
"""

from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages


class SupportState(TypedDict):
    """
    State structure for the Customer Support Automation System.

    This TypedDict manages all information flowing through the LangGraph workflow,
    including customer messages, routing decisions, retrieved context, approval status,
    and generated responses at each stage of the pipeline.
    """
    # Conversation history - uses add_messages reducer to append (not overwrite) messages
    messages: Annotated[list, add_messages]

    # Classified intent from the Router node (e.g., 'Sales', 'Technical', 'Billing', 'Account', 'Memory')
    intent: str

    # Flag for high-risk requests that require human supervisor approval
    requires_approval: bool

    # RAG-retrieved context from knowledge base documents (policy, pricing, technical, FAQ)
    context: str

    # Initial response drafted by the specialized department agent
    department_response: str

    # Final polished response refined by the Supervisor agent
    final_response: str
