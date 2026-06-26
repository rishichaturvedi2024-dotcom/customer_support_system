"""
rag.py - RAG (Retrieval-Augmented Generation) Pipeline

This module implements the RAG pipeline for the Customer Support Automation System.
It loads company knowledge base documents, splits them into chunks, generates vector
embeddings using Ollama's nomic-embed-text model, stores them in a ChromaDB vector
store, and provides a retriever for fetching relevant context during query processing.

Knowledge Base Documents:
    - policy.txt:    Company policies (refunds, cancellations, data handling, SLAs)
    - pricing.txt:   Pricing guide (Basic, Professional, Enterprise plans)
    - technical.txt: Technical manual (installation, known bugs, troubleshooting)
    - faq.txt:       Frequently asked questions (password reset, support hours, etc.)

Embedding Model: Ollama nomic-embed-text (runs locally, no API key required)
Vector Store: ChromaDB (persisted to disk in chroma_db/ directory)
Retriever: Returns top-3 most relevant document chunks for each query
"""

import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


def initialize_retriever():
    """
    Initialize the RAG retriever by loading documents, creating embeddings,
    and building the ChromaDB vector store.

    Steps:
        1. Initialize Ollama embeddings (nomic-embed-text model).
        2. Load all knowledge base documents from the data/ directory.
        3. Split documents into 500-character chunks with 50-char overlap.
        4. Create/load the ChromaDB vector store with document embeddings.
        5. Return a retriever configured to fetch the top-3 most relevant chunks.

    Returns:
        VectorStoreRetriever: A LangChain retriever that fetches relevant document
        chunks from the ChromaDB vector store based on semantic similarity.
    """
    # Initialize Ollama embeddings using the nomic-embed-text model (runs locally)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Load knowledge base documents from the data/ directory
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    files = ["policy.txt", "pricing.txt", "technical.txt", "faq.txt"]

    documents = []
    for file in files:
        filepath = os.path.join(data_dir, file)
        if os.path.exists(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
                # Create a LangChain Document with metadata tracking the source file
                documents.append(Document(page_content=text, metadata={"source": file}))

    # Split documents into smaller chunks for more precise retrieval
    # chunk_size=500 characters, chunk_overlap=50 to maintain context across boundaries
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.split_documents(documents)

    # Persist the vector store to disk so it doesn't need to be rebuilt every run
    persist_dir = os.path.join(os.path.dirname(__file__), "..", "chroma_db")

    # Create ChromaDB vector store from document chunks and their embeddings
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_dir
    )

    # Return a retriever that fetches the top-3 most relevant document chunks
    return vectorstore.as_retriever(search_kwargs={"k": 3})


# Initialize the retriever at module level so it's available for import by nodes.py
retriever = initialize_retriever()
