# AI-Powered Customer Support Automation System

An intelligent LangGraph-based Customer Support Automation System built to streamline and automate customer service interactions. The system uses a multi-agent workflow to classify customer queries, route them to specialized department agents, retrieve relevant knowledge base context via Retrieval-Augmented Generation (RAG), and generate professional responses. It maintains conversation memory and enforces a human-in-the-loop approval mechanism for high-risk requests.

## Architecture Overview

```text
Customer Query → Router (Intent Classification)
                    ├── Sales Agent (RAG)
                    ├── Technical Agent (RAG)
                    ├── Billing Agent (RAG)
                    ├── Account Agent (RAG)
                    └── Memory Agent (History)
                            │
                    ┌───────▼────────┐
                    │ Requires       │
                    │ Approval?      │
                    ├── Yes → Human-in-the-Loop → Supervisor → Response
                    └── No  → Supervisor → Response
```

## Key Features

- **Intent Classification:** Uses an LLM (LLaMA 3) with structured output to accurately classify customer queries into specialized categories (Sales, Technical, Billing, Account, or Memory).
- **Conditional Routing:** LangGraph conditional edges efficiently route queries to the appropriate specialized department agent based on the classified intent.
- **Specialized Department Agents:** Four dedicated agents (Sales, Technical, Billing, Account) each handle domain-specific queries using RAG-retrieved context for highly accurate answers.
- **Retrieval-Augmented Generation (RAG) Pipeline:** Integrates a ChromaDB vector store with `nomic-embed-text` embeddings to retrieve relevant context from company knowledge base documents (policies, pricing, technical manuals, FAQs).
- **Persistent Conversation Memory:** Utilizes LangGraph's SqliteSaver checkpointer to persist conversation history across sessions, enabling the Memory agent to seamlessly recall past interactions and provide context-aware support.
- **Human-in-the-Loop Approval:** High-risk requests (e.g., refunds, cancellations, account closures, compensation, escalations) automatically trigger a workflow interrupt, pausing the graph for human supervisor review and approval.
- **Supervisor Quality Control Agent:** A final quality-control node that refines department responses to ensure they are professional, polite, and clear before they are sent to the customer.

## Tech Stack

| Component        | Technology                          |
|------------------|-------------------------------------|
| **Orchestration**| LangGraph, LangChain                |
| **LLM**          | Ollama (LLaMA 3 - runs locally)     |
| **Embeddings**   | Ollama (nomic-embed-text)           |
| **Vector Store** | ChromaDB                            |
| **Memory**       | SQLite (via LangGraph SqliteSaver)  |

## Project Structure

```text
customer_support_system/
├── main.py                  # Entry point - demonstrates workflow processing
├── requirements.txt         # Python dependencies
├── .env                     # Environment variables
├── README.md                # Project documentation
├── app/
│   ├── state.py             # SupportState TypedDict definition
│   ├── graph.py             # LangGraph workflow compilation & routing logic
│   ├── nodes.py             # LangGraph node functions (router, agents, supervisor)
│   └── rag.py               # RAG pipeline (embeddings, vector store, retriever)
├── data/
│   ├── policy.txt           # Company policy document
│   ├── pricing.txt          # Pricing guide
│   ├── technical.txt        # Technical manual
│   └── faq.txt              # FAQ document
├── chroma_db/               # ChromaDB vector store (auto-generated)
├── memory.db                # SQLite memory database (auto-generated)
└── workflow.png             # LangGraph workflow diagram (auto-generated)
```

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running locally.
- Required Ollama models downloaded:
  - `llama3` (for intent classification and response generation)
  - `nomic-embed-text` (for RAG document embeddings)

## Setup Instructions

1. **Install Ollama** from [ollama.com/download](https://ollama.com/download).

2. **Pull the required models:**
   ```bash
   ollama pull llama3
   ollama pull nomic-embed-text
   ```

3. **Start the Ollama server** (if not already running as a background service):
   ```bash
   ollama serve
   ```

4. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # macOS/Linux
   source .venv/bin/activate
   ```

5. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

Run the demonstration script:
```bash
python main.py
```

This script will:
1. Compile the LangGraph workflow and generate an architectural diagram (`workflow.png`).
2. Process 5 sample customer queries to demonstrate different system capabilities.
3. Generate a `memory.db` file to store the conversation history.

## Demonstration Queries & Expected Behavior

| # | Sample Query | Expected Route | Key Feature Demonstrated |
|---|-------|---------------|-------------|
| 1 | "What are the pricing plans available for your software?" | Sales | RAG retrieval from `pricing.txt` |
| 2 | "I forgot my account password." | Account | RAG retrieval from `faq.txt` |
| 3 | "My application crashes whenever I upload a file." | Technical | RAG retrieval from `technical.txt` |
| 4 | "I need a refund for my annual subscription." | Billing | Human-in-the-loop workflow pause & approval |
| 5 | "What was my previous support issue?" | Memory | SQLite memory and conversation history recall |
