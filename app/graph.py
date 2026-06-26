"""
graph.py - LangGraph Workflow Definition (Tasks 1, 4, 7, 8)

This module defines and compiles the LangGraph workflow for the Customer Support
Automation System. It wires together all nodes, conditional edges, and the
SQLite-based memory checkpointer into a single executable graph.

Workflow Flow:
    START → router → [Sales|Technical|Billing|Account|Memory] → requires_approval?
        → Yes: human_approval (interrupt) → supervisor → END
        → No:  supervisor → END

Key Features:
    - LangGraph StateGraph workflow design
    - Conditional routing based on classified intent
    - SQLite memory via SqliteSaver checkpointer
    - Human-in-the-loop via interrupt_before on human_approval node
"""

import sqlite3
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from app.state import SupportState
from app.nodes import (
    router_node, sales_node, tech_node, billing_node,
    account_node, memory_node, supervisor_node
)


# ============================================================================
# Conditional Routing Functions
# ============================================================================

def route_to_department(state: SupportState):
    """
    Conditional routing function that directs the query to the appropriate
    department node based on the intent classified by the router.

    Returns the intent string which maps to a department node name
    (e.g., 'Sales', 'Technical', 'Billing', 'Account', 'Memory').
    """
    return state["intent"]


def route_after_department(state: SupportState):
    """
    Conditional routing function that determines whether the query requires
    human approval or can go directly to the supervisor.

    High-risk requests (refunds, cancellations, etc.) are routed to the
    human_approval node, which triggers an interrupt for manual review.
    All other requests go directly to the supervisor for response refinement.
    """
    if state.get("requires_approval", False):
        return "human_approval"
    return "supervisor"


# ============================================================================
# Human-in-the-Loop Approval Node
# ============================================================================

def human_approval_node(state: SupportState):
    """
    Human Approval Node - acts as a checkpoint for high-risk requests.

    This is a pass-through node that does not modify the state. Its purpose is
    to serve as an interrupt point (configured via interrupt_before in compile).
    When the graph reaches this node, execution pauses and waits for human
    supervisor approval before continuing to the supervisor node.

    High-risk requests that trigger this interrupt include:
    - Refund requests
    - Subscription cancellation
    - Account closure requests
    - Compensation requests
    - Escalation to management
    """
    return state


# ============================================================================
# Workflow Compilation
# ============================================================================

def compile_graph(db_path="memory.db"):
    """
    Compiles the complete LangGraph workflow with all nodes, edges, memory,
    and human-in-the-loop interrupt configuration.

    Args:
        db_path: Path to the SQLite database file for conversation memory.
                 Defaults to 'memory.db' in the project root.

    Returns:
        CompiledStateGraph: The compiled LangGraph workflow ready for execution.

    Graph Structure:
        - Nodes: router, Sales, Technical, Billing, Account, Memory,
                 human_approval, supervisor
        - Edges: START → router (always)
                 router → department (conditional on intent)
                 department → human_approval OR supervisor (conditional on requires_approval)
                 human_approval → supervisor (always)
                 supervisor → END (always)
    """
    # Initialize the StateGraph with SupportState as the shared state schema
    builder = StateGraph(SupportState)

    # --- Add all workflow nodes ---
    builder.add_node("router", router_node)              # Intent classification
    builder.add_node("Sales", sales_node)                # Sales department agent
    builder.add_node("Technical", tech_node)             # Technical support agent
    builder.add_node("Billing", billing_node)            # Billing department agent
    builder.add_node("Account", account_node)            # Account department agent
    builder.add_node("Memory", memory_node)              # Memory recall agent
    builder.add_node("human_approval", human_approval_node)  # Human-in-the-loop
    builder.add_node("supervisor", supervisor_node)      # Response quality control

    # --- Define workflow edges ---

    # Entry point: all queries start at the router
    builder.add_edge(START, "router")

    # Conditional routing from router to the appropriate department
    builder.add_conditional_edges("router", route_to_department, {
        "Sales": "Sales",
        "Technical": "Technical",
        "Billing": "Billing",
        "Account": "Account",
        "Memory": "Memory"
    })

    # After each department, check if human approval is needed
    departments = ["Sales", "Technical", "Billing", "Account", "Memory"]
    for dept in departments:
        builder.add_conditional_edges(dept, route_after_department, {
            "human_approval": "human_approval",
            "supervisor": "supervisor"
        })

    # After human approval, always proceed to supervisor
    builder.add_edge("human_approval", "supervisor")

    # After supervisor, the workflow ends
    builder.add_edge("supervisor", END)

    # --- SQLite Memory Setup ---
    # Connect to SQLite database for persistent conversation memory
    conn = sqlite3.connect(db_path, check_same_thread=False)
    memory = SqliteSaver(conn)

    # --- Compile with human-in-the-loop interrupt ---
    # interrupt_before=["human_approval"] pauses execution before the human_approval
    # node, allowing a human supervisor to review and approve high-risk requests
    return builder.compile(checkpointer=memory, interrupt_before=["human_approval"])
