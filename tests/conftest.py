"""Fakes that stand in for Ollama, so tests are fast and need no model."""

import hashlib
import re
import sqlite3

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from app.config import ROOT
from app.graph import build_graph
from app.rag import build_retriever
from app.service import SupportService
from app.store import Store


class WordEmbeddings(Embeddings):
    """Bag-of-words vectors: texts that share words end up close together."""

    def embed_query(self, text):
        vector = [0.001] * 256
        for word in re.findall(r"[a-z]{3,}", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class FakeLLM:
    """Returns a scripted route and replies, and records every prompt."""

    def __init__(self, intent="Sales", action="none", replies=("Happy to help.",)):
        self.route = {"intent": intent, "action": action}
        self.replies = list(replies)
        self.prompts = []

    def with_structured_output(self, schema):
        outer = self

        class Router:
            def invoke(self, messages):
                return None if outer.route is None else schema(**outer.route)

        return Router()

    def invoke(self, messages):
        self.prompts.append(messages)
        return AIMessage(self.replies.pop(0) if len(self.replies) > 1 else self.replies[0])


@pytest.fixture
def retriever(tmp_path):
    return build_retriever(str(ROOT / "data"), str(tmp_path / "index"), WordEmbeddings(), "fake")


@pytest.fixture
def store(tmp_path):
    return Store(str(tmp_path / "support.db"))


@pytest.fixture
def make_service(retriever, store, tmp_path):
    def make(llm):
        memory = SqliteSaver(sqlite3.connect(tmp_path / "memory.db", check_same_thread=False))
        return SupportService(build_graph(llm, retriever, store, memory), store)

    return make


@pytest.fixture
def chat(store):
    """Id of a new conversation with Asha, who is inside the full refund period."""
    return store.start_conversation("asha")[0]
