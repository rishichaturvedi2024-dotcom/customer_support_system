import pytest

from app.config import ROOT
from app.rag import build_retriever, load_documents, split_document
from tests.conftest import WordEmbeddings


def count(retriever):
    return retriever.vectorstore._collection.count()


def test_each_section_becomes_one_named_chunk():
    sections = {d.metadata["section"] for d in load_documents(str(ROOT / "data"))}
    assert {"Refund Policy", "Basic Plan", "Application Errors", "Where can I request an invoice?"} <= sections


def test_title_blocks_are_not_indexed():
    assert "Pricing Guide" not in {d.metadata["section"] for d in load_documents(str(ROOT / "data"))}


@pytest.mark.parametrize(
    "query, section",
    [
        ("My application crashes whenever I upload a file", "Application Errors"),
        ("refund for my annual subscription", "Refund Policy"),
        ("I forgot my account password", "How do I change my account password?"),
    ],
)
def test_most_relevant_section_comes_first(retriever, query, section):
    assert retriever.invoke(query)[0].metadata["section"] == section


def test_unstructured_file_is_kept_whole():
    docs = split_document("Just one line of text", "note.txt")
    assert [d.page_content for d in docs] == ["Just one line of text"]


def test_reindexing_does_not_duplicate_chunks(tmp_path):
    args = (str(ROOT / "data"), str(tmp_path / "i"), WordEmbeddings(), "fake")
    first = count(build_retriever(*args))
    assert count(build_retriever(*args)) == first == len(load_documents(str(ROOT / "data")))


def test_edited_text_replaces_the_old_version(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    file = data / "p.txt"
    args = (str(data), str(tmp_path / "i"), WordEmbeddings(), "fake")
    file.write_text("1. Basic Plan:\n- $19/month")
    build_retriever(*args)
    file.write_text("1. Basic Plan:\n- $25/month")
    found = build_retriever(*args).invoke("basic plan month")
    assert [d.page_content for d in found] == ["1. Basic Plan:\n- $25/month"]


def test_missing_knowledge_base_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(str(tmp_path))
