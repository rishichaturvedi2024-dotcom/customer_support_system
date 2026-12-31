"""
Workflow definition.

START -> router -> answer          a question
                -> request_action  something only a supervisor may do
"""

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from app.config import Settings
from app.nodes import Nodes
from app.state import SupportState


def build_graph(llm, retriever, store, checkpointer):
    nodes = Nodes(llm, retriever, store)
    builder = StateGraph(SupportState)
    builder.add_node("router", nodes.router)
    builder.add_node("answer", nodes.answer)
    builder.add_node("request_action", nodes.request_action)
    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router", lambda s: "answer" if s["action"] == "none" else "request_action", ["answer", "request_action"]
    )
    builder.add_edge("answer", END)
    builder.add_edge("request_action", END)
    return builder.compile(checkpointer=checkpointer)


def connect_models(s: Settings):
    """Return the chat model and a retriever, both served by Ollama."""
    from langchain_ollama import ChatOllama, OllamaEmbeddings

    from app.rag import build_retriever

    client = {"timeout": s.timeout_seconds}
    llm = ChatOllama(model=s.llm_model, base_url=s.ollama_url, temperature=0, client_kwargs=client)
    embeddings = OllamaEmbeddings(model=s.embed_model, base_url=s.ollama_url, client_kwargs=client)
    return llm, build_retriever(s.data_dir, s.index_dir, embeddings, s.embed_model, s.top_k)


def create_graph(settings: Settings, store):
    llm, retriever = connect_models(settings)
    memory = SqliteSaver(sqlite3.connect(settings.memory_db, check_same_thread=False))
    return build_graph(llm, retriever, store, memory)
