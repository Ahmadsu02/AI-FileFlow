"""
tests/test_rag.py - Unit tests for RAG pipeline
Tests: FileReader, Indexer, Retriever
"""

import pytest
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from rag.reader import FileReader
from rag.indexer import Indexer
from rag.retriever import Retriever
from config import DEFAULT_SANDBOX, ensure_sandbox_exists


# ============================================================
# Fixtures
# ============================================================
@pytest.fixture(autouse=True)
def setup_sandbox():
    """Create sandbox before each test, clean up after."""
    ensure_sandbox_exists()
    test_dir = DEFAULT_SANDBOX / "rag_test_tmp"
    test_dir.mkdir(exist_ok=True)
    yield test_dir
    import shutil
    if test_dir.exists():
        shutil.rmtree(str(test_dir))


@pytest.fixture
def sample_txt(setup_sandbox):
    f = setup_sandbox / "invoices.txt"
    f.write_text(
        "Invoice #1001 - Client: Ahmed Hassan - Amount: $500\n"
        "Invoice #1002 - Client: Sara Mohamed - Amount: $750\n"
        "Invoice #1003 - Client: Leen Ahmad - Amount: $1200",
        encoding="utf-8"
    )
    return f


@pytest.fixture
def sample_md(setup_sandbox):
    f = setup_sandbox / "notes.md"
    f.write_text(
        "# Meeting Notes\n"
        "We discussed the AI-FileFlow project.\n"
        "Next steps: finish RAG engine and connect to Claude API.",
        encoding="utf-8"
    )
    return f


@pytest.fixture
def built_indexer(setup_sandbox, sample_txt, sample_md):
    """Returns a ready-to-use Indexer with indexed files."""
    reader = FileReader()
    results = reader.read_folder(setup_sandbox)
    indexer = Indexer()
    indexer.index_documents(results)
    indexer.build_index()
    return indexer


# ============================================================
# Tests: FileReader
# ============================================================
def test_read_txt_file(sample_txt):
    reader = FileReader()
    result = reader.read(sample_txt)
    assert result["success"] is True
    assert "Ahmed Hassan" in result["text"]
    assert result["num_chars"] > 0


def test_read_md_file(sample_md):
    reader = FileReader()
    result = reader.read(sample_md)
    assert result["success"] is True
    assert "AI-FileFlow" in result["text"]


def test_read_unsupported_extension(setup_sandbox):
    fake = setup_sandbox / "image.png"
    fake.write_bytes(b"fake image data")
    reader = FileReader()
    result = reader.read(fake)
    assert result["success"] is False
    assert result["error"] is not None


def test_read_nonexistent_file(setup_sandbox):
    reader = FileReader()
    result = reader.read(setup_sandbox / "ghost.txt")
    assert result["success"] is False
    assert "not found" in result["error"].lower()


def test_read_folder(setup_sandbox, sample_txt, sample_md):
    reader = FileReader()
    results = reader.read_folder(setup_sandbox)
    successful = [r for r in results if r["success"]]
    assert len(successful) >= 2


def test_read_empty_folder(setup_sandbox):
    empty_dir = setup_sandbox / "empty_dir"
    empty_dir.mkdir()
    reader = FileReader()
    results = reader.read_folder(empty_dir)
    assert len(results) == 0


# ============================================================
# Tests: Indexer
# ============================================================
def test_indexer_builds_index(built_indexer):
    assert built_indexer.is_ready()
    assert built_indexer.index.ntotal > 0


def test_indexer_chunks_created(built_indexer):
    assert len(built_indexer.chunks) > 0


def test_indexer_chunk_structure(built_indexer):
    chunk = built_indexer.chunks[0]
    assert "text" in chunk
    assert "source" in chunk
    assert "chunk_id" in chunk


def test_indexer_stats(built_indexer):
    stats = built_indexer.get_stats()
    assert stats["total_chunks"] > 0
    assert stats["total_documents"] >= 2
    assert stats["index_ready"] is True


def test_indexer_save_and_load(built_indexer, setup_sandbox):
    save_path = setup_sandbox / "test_index"
    built_indexer.save(save_path)

    new_indexer = Indexer()
    success = new_indexer.load(save_path)
    assert success is True
    assert new_indexer.is_ready()
    assert new_indexer.index.ntotal == built_indexer.index.ntotal


def test_indexer_empty_input():
    indexer = Indexer()
    indexer.index_documents([])
    assert not indexer.is_ready()


def test_indexer_skips_failed_reads(setup_sandbox):
    fake_results = [
        {"success": False, "name": "bad.txt", "text": "", "error": "failed", "path": ""},
        {"success": True,  "name": "good.txt", "text": "Some valid content here.", "path": str(setup_sandbox / "good.txt")},
    ]
    indexer = Indexer()
    indexer.index_documents(fake_results)
    indexer.build_index()
    assert indexer.is_ready()
    assert len(indexer.chunks) > 0


# ============================================================
# Tests: Retriever search
# ============================================================
def test_retriever_search_returns_results(built_indexer):
    retriever = Retriever(built_indexer)
    results = retriever.search("invoice client amount")
    assert len(results) > 0


def test_retriever_search_result_structure(built_indexer):
    retriever = Retriever(built_indexer)
    results = retriever.search("invoice")
    assert len(results) > 0
    r = results[0]
    assert "text" in r
    assert "source" in r
    assert "source_name" in r
    assert "score" in r


def test_retriever_search_relevance(built_indexer):
    retriever = Retriever(built_indexer)
    results = retriever.search("Ahmed Hassan invoice")
    texts = " ".join(r["text"] for r in results)
    assert "Ahmed" in texts or "invoice" in texts.lower()


def test_retriever_search_empty_index():
    empty_indexer = Indexer()
    retriever = Retriever(empty_indexer)
    results = retriever.search("anything")
    assert results == []


def test_retriever_top_k(built_indexer):
    retriever = Retriever(built_indexer)
    results = retriever.search("invoice", top_k=2)
    assert len(results) <= 2


# ============================================================
# Tests: Retriever ask (full RAG pipeline)
# ============================================================
def test_retriever_ask_returns_answer(built_indexer):
    retriever = Retriever(built_indexer)
    result = retriever.ask("How much did Leen Ahmad pay?")
    assert result["answer"] != ""
    assert result["chunks_used"] > 0


def test_retriever_ask_returns_sources(built_indexer):
    retriever = Retriever(built_indexer)
    result = retriever.ask("Who are the clients?")
    assert len(result["sources"]) > 0


def test_retriever_ask_returns_file_paths(built_indexer):
    retriever = Retriever(built_indexer)
    result = retriever.ask("invoice details")
    assert len(result["file_paths"]) > 0
    assert result["best_match_path"] is not None


def test_retriever_ask_empty_index():
    empty_indexer = Indexer()
    retriever = Retriever(empty_indexer)
    result = retriever.ask("anything")
    assert result["chunks_used"] == 0
    assert result["best_match_path"] is None
    assert "couldn't find" in result["answer"].lower()


def test_retriever_ask_irrelevant_question(built_indexer):
    retriever = Retriever(built_indexer)
    result = retriever.ask("What is the weather in Tokyo?")
    assert result["answer"] != ""
    # Should say it doesn't have enough info
    answer_lower = result["answer"].lower()
    assert any(phrase in answer_lower for phrase in [
        "don't have", "not found", "no information",
        "cannot find", "don't find", "not in"
    ])