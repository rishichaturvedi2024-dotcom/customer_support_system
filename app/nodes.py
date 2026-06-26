"""
nodes.py - LangGraph Node Functions for Customer Support Automation System

This module implements all the node functions used in the LangGraph workflow:
    - router_node: Intent classification using LLM with structured output.
    - Department agents: Specialized agents for Sales, Technical, Billing, Account.
    - memory_node: Handles queries about previous interactions using conversation history.
    - supervisor_node: Quality-control node that refines responses before sending to customer.

LLM: Ollama (LLaMA 3) - runs locally, no API key or rate limits required.
RAG: Uses the retriever from rag.py to fetch relevant knowledge base context.
"""

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage
from app.state import SupportState
from app.rag import retriever

# Initialize the Ollama LLM (LLaMA 3) with temperature=0 for deterministic responses
llm = ChatOllama(model="llama3", temperature=0)


# ============================================================================
# Intent Classification - Structured Output Schema
# ============================================================================

class RouterOutput(BaseModel):
    """
    Pydantic model for structured LLM output from the router node.
    The LLM returns a JSON object matching this schema, ensuring reliable
    intent classification and approval flag extraction.
    """
    intent: str = Field(
        description="The department to route to: 'Sales', 'Technical', 'Billing', 'Account', or 'Memory'"
    )
    requires_approval: bool = Field(
        description="True if the request is high-risk (refund, cancellation, closure, compensation, escalation)"
    )


# ============================================================================
# Router Node - Intent Classification & Conditional Routing
# ============================================================================

def router_node(state: SupportState):
    """
    Router Node (Entry Point of the workflow).

    Analyzes the customer's message and classifies it into one of five intents:
    Sales, Technical, Billing, Account, or Memory. Also determines whether
    the request is high-risk and requires human supervisor approval.

    Uses LLM with structured output (Pydantic schema) to ensure reliable
    JSON parsing of the classification result.

    Args:
        state: Current SupportState containing the customer's messages.

    Returns:
        dict with 'intent' (str) and 'requires_approval' (bool) fields.
    """
    messages = state["messages"]
    last_message = messages[-1].content

    # System prompt instructs the LLM on how to classify intents and flag high-risk requests
    system_prompt = """You are a routing agent for ABC Technologies Customer Support.
    Classify the customer's query into one of the following intents:
    - 'Sales': Product information, subscription plans, pricing details
    - 'Technical': Application errors, installation issues, login problems, configuration issues
    - 'Billing': Invoice requests, payment issues, refund requests
    - 'Account': Password reset, profile updates, account activation/deactivation
    - 'Memory': Questions about previous interactions or past issues (e.g., 'What was my previous issue?')
    
    Also, determine if it requires human approval. The following require approval:
    - Refund requests
    - Subscription cancellation
    - Account closure requests
    - Compensation requests
    - Escalation to management
    """

    # Use structured output to get a reliable JSON response matching RouterOutput schema
    structured_llm = llm.with_structured_output(RouterOutput)
    response = structured_llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=last_message)
    ])

    return {"intent": response.intent, "requires_approval": response.requires_approval}


# ============================================================================
# Specialized Department Agents with RAG Integration
# ============================================================================

def _department_agent(state: SupportState, department: str) -> dict:
    """
    Generic department agent that handles queries using RAG-retrieved context.

    This is the shared implementation for all four department agents (Sales,
    Technical, Billing, Account). It:
    1. Retrieves relevant documents from the ChromaDB vector store via RAG.
    2. Constructs a prompt with the retrieved context and customer query.
    3. Generates a department-specific response using the LLM.

    Args:
        state: Current SupportState containing the customer's messages.
        department: Name of the department (e.g., 'Sales', 'Technical').

    Returns:
        dict with 'context' (retrieved RAG text) and 'department_response' (LLM output).
    """
    messages = state["messages"]
    last_message = messages[-1].content

    # RAG Retrieval - fetch top-3 relevant document chunks from ChromaDB
    docs = retriever.invoke(last_message)
    context = "\n".join([doc.page_content for doc in docs])

    # Construct the department-specific prompt with RAG context
    prompt = f"""You are a {department} Support Agent for ABC Technologies.
    Use the following context from our knowledge base to answer the customer's query.
    If the context doesn't contain the answer, do your best to assist them based on standard policies.
    
    Context:
    {context}
    
    Customer Query:
    {last_message}
    """

    # Generate the department response using the LLM
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"context": context, "department_response": response.content}


def sales_node(state: SupportState):
    """Sales Support Agent - handles product info, pricing, subscription queries."""
    return _department_agent(state, "Sales")


def tech_node(state: SupportState):
    """Technical Support Agent - handles app errors, installation, login issues."""
    return _department_agent(state, "Technical")


def billing_node(state: SupportState):
    """Billing Support Agent - handles invoices, payments, refund requests."""
    return _department_agent(state, "Billing")


def account_node(state: SupportState):
    """Account Support Agent - handles password resets, profile updates, account management."""
    return _department_agent(state, "Account")


# ============================================================================
# Memory Agent - Conversation History Recall
# ============================================================================

def memory_node(state: SupportState):
    """
    Memory Agent - handles queries about previous customer interactions.

    Unlike department agents, this node does NOT use RAG retrieval. Instead,
    it passes the full conversation history (stored via SQLite checkpointer)
    to the LLM, which reviews past messages to answer the customer's query.

    This enables the system to recall previous issues, e.g.:
    "What was my previous support issue?" → "Your previous issue was about a refund."

    Args:
        state: Current SupportState containing the full message history.

    Returns:
        dict with 'department_response' containing the memory-based answer.
    """
    messages = state["messages"]
    last_message = messages[-1].content

    prompt = f"""You are a memory agent. The user is asking about their previous interactions.
    Review the conversation history and answer their query.
    
    Customer Query: {last_message}
    """

    # Pass the entire conversation history along with the system prompt to the LLM
    response = llm.invoke([SystemMessage(content=prompt)] + messages)
    return {"department_response": response.content}


# ============================================================================
# Supervisor Agent - Response Quality Control
# ============================================================================

def supervisor_node(state: SupportState):
    """
    Supervisor Agent - final quality-control node in the workflow.

    Takes the drafted response from the department agent and refines it to be
    highly professional, polite, and clear before it is sent to the customer.
    This is the last node before the workflow ends.

    Args:
        state: Current SupportState containing the department_response.

    Returns:
        dict with 'final_response' (refined text) and 'messages' (appended to history).
    """
    department_response = state.get("department_response", "")
    messages = state["messages"]
    last_message = messages[-1].content

    # Prompt the supervisor to refine the drafted department response
    prompt = f"""You are a Support Supervisor. Review the drafted response from the department agent 
    and refine it to be highly professional, polite, and clear before it's sent to the customer.
    
    Customer Query: {last_message}
    Drafted Response: {department_response}
    
    Provide the final refined response."""

    # Generate the final polished response
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"final_response": response.content, "messages": [response.content]}
