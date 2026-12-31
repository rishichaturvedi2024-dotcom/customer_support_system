"""
Knowledge base indexing and retrieval.

Documents are split on their own structure (one numbered section or one Q&A per
chunk) rather than every 500 characters, so a policy is never cut in half and
each chunk can be cited by name.

Chunk ids are hashes of the content, so re-indexing is idempotent: running the
app twice does not duplicate chunks, and edited or deleted text is replaced.
"""

import hashlib
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

_SECTION = re.compile(r"^(?=\d+\.\s)", re.MULTILINE)
_QUESTION = re.compile(r"^(?=Q:\s)", re.MULTILINE)


def split_document(text: str, source: str) -> list[Document]:
    """Split a knowledge base file into one Document per section or Q&A."""
    splitter = _QUESTION if re.search(r"^Q:\s", text, re.MULTILINE) else _SECTION
    chunks = []
    for part in splitter.split(text):
        part = part.strip()
        lines = part.splitlines()
        # Skip title blocks: a heading with no content would only crowd out real answers.
        if not any(line.strip() and not line.rstrip().endswith(":") for line in lines[1:]):
            continue
        title = re.sub(r"^(\d+\.|Q:)\s*", "", lines[0]).rstrip(":").strip()
        chunks.append(Document(page_content=part, metadata={"source": source, "section": title}))
    # An unstructured file is still worth indexing as a whole.
    return chunks or [Document(page_content=text.strip(), metadata={"source": source, "section": "Full text"})]


def load_documents(data_dir: str) -> list[Document]:
    files = sorted(Path(data_dir).glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt knowledge base files found in {data_dir}")
    return [d for f in files for d in split_document(f.read_text(encoding="utf-8"), f.name)]


def _chunk_id(doc: Document) -> str:
    key = f"{doc.metadata['source']}\0{doc.page_content}"
    return hashlib.sha256(key.encode()).hexdigest()


def build_retriever(data_dir: str, index_dir: str, embeddings: Embeddings, embed_model: str, top_k: int = 3):
    """Sync the vector store with the files on disk and return a retriever."""
    # Vectors from different embedding models must never share a collection.
    collection = "kb-" + hashlib.sha256(embed_model.encode()).hexdigest()[:12]
    store = Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=index_dir,
        # Chroma's default (L2) favours short chunks when vectors are not normalised.
        collection_configuration={"hnsw": {"space": "cosine"}},
    )

    wanted = {_chunk_id(d): d for d in load_documents(data_dir)}
    existing = set(store.get(include=[])["ids"])

    if stale := existing - wanted.keys():
        store.delete(ids=list(stale))
    if new := wanted.keys() - existing:
        store.add_documents([wanted[i] for i in new], ids=list(new))
    return store.as_retriever(search_kwargs={"k": top_k})


def cite(docs: list[Document]) -> list[str]:
    return [f"{d.metadata['source']} > {d.metadata['section']}" for d in docs]
