"""
main.py - Entry Point for Customer Support Automation System

This script demonstrates the complete AI-Powered Customer Support Automation System
by running 5 sample customer queries through the LangGraph workflow.

It showcases all implemented features:
    - Intent classification and conditional routing
    - Specialized department agents with RAG retrieval
    - SQLite-based conversation memory
    - Human-in-the-loop approval for high-risk requests
    - Supervisor agent for response quality control
    - Workflow diagram generation
"""

import os
import sys
from dotenv import load_dotenv

# Load environment variables FIRST before other imports
load_dotenv()

from langchain_core.messages import HumanMessage
from app.graph import compile_graph


def print_separator():
    """Print a visual separator line between query outputs."""
    print("=" * 80)


def main():
    """
    Main demonstration function that runs 5 sample customer queries through
    the LangGraph workflow and displays the results.

    The function:
    1. Compiles the LangGraph workflow with SQLite memory.
    2. Generates the workflow architecture diagram (workflow.png).
    3. Processes each query through the full pipeline.
    4. Handles human-in-the-loop interrupts for high-risk requests.
    5. Displays the routing decision and final response for each query.
    """
    # Step 1: Compile the LangGraph workflow with SQLite memory persistence
    print("Compiling LangGraph workflow...")
    graph = compile_graph(db_path="memory.db")

    # Step 2: Generate the workflow architecture diagram
    try:
        png_data = graph.get_graph().draw_mermaid_png()
        with open("workflow.png", "wb") as f:
            f.write(png_data)
        print("Workflow diagram saved to workflow.png")
    except Exception as e:
        print(f"Note: Could not generate PNG diagram: {e}")

    # Step 3: Define the 5 sample customer queries for demonstration
    queries = [
        "What are the pricing plans available for your software?",   # → Sales (RAG)
        "I forgot my account password.",                              # → Account (RAG)
        "My application crashes whenever I upload a file.",           # → Technical (RAG)
        "I need a refund for my annual subscription.",                # → Billing (Human Approval)
        "What was my previous support issue?"                         # → Memory (History Recall)
    ]

    # Use a consistent thread_id to maintain conversation history across queries
    config = {"configurable": {"thread_id": "customer_123"}}

    # Step 4: Process each query through the LangGraph workflow
    for i, query in enumerate(queries, 1):
        print_separator()
        print(f"Query {i}: {query}")

        # Create the initial state with the customer's message
        initial_state = {"messages": [HumanMessage(content=query)]}

        # Stream the graph execution (processes through router → department → supervisor)
        for event in graph.stream(initial_state, config, stream_mode="values"):
            pass

        # Check if the graph paused for human approval
        final_state = graph.get_state(config)
        state_values = final_state.values

        if "requires_approval" in state_values and state_values["requires_approval"]:
            if final_state.next and final_state.next[0] == "human_approval":
                print(">>> System paused for HUMAN APPROVAL (High Risk Request) <<<")
                print(f"Intent identified: {state_values.get('intent')}")
                print("Approving request automatically for demonstration...")

                # Resume the graph after approval (in production, this would wait for real approval)
                for event in graph.stream(None, config, stream_mode="values"):
                    pass

        # Display the final routing decision and response
        final_state = graph.get_state(config).values
        intent = final_state.get('intent', 'Unknown')
        print(f"Routed to: {intent}")

        if 'messages' in final_state and len(final_state['messages']) > 0:
            print(f"Final Response:\n{final_state['messages'][-1].content}")


if __name__ == "__main__":
    main()
