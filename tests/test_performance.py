"""
tests/test_performance.py - Performance benchmarks for AI-FileFlow
Tests response times against the requirements defined in the proposal:
- Simple file operations : <= 3 seconds
- RAG index build (500 files): <= 2 minutes
- RAG query response : <= 10 seconds
"""

import time
import pytest
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from core.sandbox import Sandbox
from core.file_agent import FileAgent
from config import DEFAULT_SANDBOX, ensure_sandbox_exists


# ============================================================
# Fixtures
# ============================================================
@pytest.fixture(autouse=True)
def setup_sandbox():
    ensure_sandbox_exists()
    test_dir = DEFAULT_SANDBOX / "perf_test_tmp"
    test_dir.mkdir(exist_ok=True)
    yield test_dir
    import shutil
    if test_dir.exists():
        shutil.rmtree(str(test_dir))


@pytest.fixture
def agent():
    sb = Sandbox()
    return FileAgent(sb)


@pytest.fixture
def sample_file(setup_sandbox):
    f = setup_sandbox / "perf_sample.txt"
    f.write_text("Performance test file content.", encoding="utf-8")
    return f


# ============================================================
# Helper
# ============================================================
def assert_time(start: float, limit: float, operation: str):
    elapsed = time.time() - start
    print(f"\n  [{operation}] took {elapsed:.2f}s (limit: {limit}s)")
    assert elapsed <= limit, (
        f"{operation} took {elapsed:.2f}s — exceeds limit of {limit}s"
    )
    return elapsed


# ============================================================
# Tests: File Operations <= 3 seconds
# ============================================================
def test_create_file_performance(agent, setup_sandbox):
    path = setup_sandbox / "new_perf.txt"
    start = time.time()
    agent.create_file(path, "Hello performance test")
    assert_time(start, 3.0, "create_file")


def test_rename_file_performance(agent, sample_file):
    start = time.time()
    agent.rename_file(sample_file, "renamed_perf.txt")
    assert_time(start, 3.0, "rename_file")


def test_move_file_performance(agent, sample_file, setup_sandbox):
    dest = setup_sandbox / "moved"
    dest.mkdir()
    start = time.time()
    agent.move_file(sample_file, dest)
    assert_time(start, 3.0, "move_file")


def test_copy_file_performance(agent, sample_file, setup_sandbox):
    dest = setup_sandbox / "copy_perf.txt"
    start = time.time()
    agent.copy_file(sample_file, dest)
    assert_time(start, 3.0, "copy_file")


def test_delete_file_performance(agent, sample_file):
    start = time.time()
    agent.delete_file(sample_file, confirmed=True)
    assert_time(start, 3.0, "delete_file")


def test_list_folder_performance(agent, setup_sandbox):
    # Create 50 files for realistic test
    for i in range(50):
        (setup_sandbox / f"file_{i}.txt").write_text(f"content {i}", encoding="utf-8")
    start = time.time()
    agent.list_folder(setup_sandbox)
    assert_time(start, 3.0, "list_folder (50 files)")


def test_find_files_advanced_performance(agent, setup_sandbox):
    for i in range(50):
        (setup_sandbox / f"doc_{i}.txt").write_text(f"content {i}", encoding="utf-8")
    start = time.time()
    agent.find_files_advanced(setup_sandbox, extension=".txt")
    assert_time(start, 3.0, "find_files_advanced (50 files)")


def test_batch_operation_performance(agent, setup_sandbox):
    for i in range(50):
        (setup_sandbox / f"batch_{i}.txt").write_text(f"content {i}", encoding="utf-8")
    start = time.time()
    agent.batch_operation(setup_sandbox, operation="list", extension=".txt")
    assert_time(start, 3.0, "batch_operation list (50 files)")


# ============================================================
# Tests: RAG Index Build <= 2 minutes
# ============================================================
def test_rag_index_build_performance(setup_sandbox):
    from rag.reader import FileReader
    from rag.indexer import Indexer

    # Create 20 realistic files (simulating course materials)
    for i in range(20):
        (setup_sandbox / f"lecture_{i}.txt").write_text(
            f"Lecture {i}: This document covers important topics in computer science. "
            f"Topics include algorithms, data structures, operating systems, and networks. "
            f"Students should review this material before the exam. " * 10,
            encoding="utf-8"
        )

    reader = FileReader()
    results = reader.read_folder(setup_sandbox)

    start = time.time()
    indexer = Indexer()
    indexer.index_documents(results)
    indexer.build_index()
    elapsed = assert_time(start, 120.0, "RAG index build (20 files)")

    stats = indexer.get_stats()
    print(f"  Indexed: {stats['total_documents']} docs, {stats['total_chunks']} chunks")


# ============================================================
# Tests: RAG Query Response <= 10 seconds
# ============================================================
def test_rag_query_performance(setup_sandbox):
    from rag.reader import FileReader
    from rag.indexer import Indexer
    from rag.retriever import Retriever

    # Setup index
    (setup_sandbox / "invoice_data.txt").write_text(
        "Invoice #1001 - Client: Ahmed Hassan - Amount: $500 - Date: 2024-01-15\n"
        "Invoice #1002 - Client: Sara Mohamed - Amount: $750 - Date: 2024-02-20\n"
        "Invoice #1003 - Client: Leen Ahmad - Amount: $1200 - Date: 2024-03-10",
        encoding="utf-8"
    )

    reader = FileReader()
    results = reader.read_folder(setup_sandbox)
    indexer = Indexer()
    indexer.index_documents(results)
    indexer.build_index()
    retriever = Retriever(indexer)

    # Measure query time
    start = time.time()
    result = retriever.ask("How much did Ahmed Hassan pay?")
    elapsed = assert_time(start, 10.0, "RAG query response")

    assert result["answer"] != ""
    assert result["chunks_used"] > 0
    print(f"  Answer preview: {result['answer'][:80]}...")


def test_rag_search_performance(setup_sandbox):
    from rag.reader import FileReader
    from rag.indexer import Indexer
    from rag.retriever import Retriever

    (setup_sandbox / "notes.txt").write_text(
        "Meeting notes about project deadlines and milestones. "
        "The team discussed the AI-FileFlow features and roadmap.",
        encoding="utf-8"
    )

    reader = FileReader()
    results = reader.read_folder(setup_sandbox)
    indexer = Indexer()
    indexer.index_documents(results)
    indexer.build_index()
    retriever = Retriever(indexer)

    start = time.time()
    results = retriever.search("project deadlines")
    assert_time(start, 10.0, "RAG search (vector only)")

    assert len(results) > 0


# ============================================================
# Summary report
# ============================================================
def test_performance_summary(agent, setup_sandbox):
    """Print a summary of all performance results."""
    print("\n" + "="*50)
    print("  AI-FileFlow Performance Summary")
    print("="*50)

    results = {}

    # File ops
    f = setup_sandbox / "summary_test.txt"
    f.write_text("test", encoding="utf-8")

    start = time.time()
    agent.list_folder(setup_sandbox)
    results["list_folder"] = time.time() - start

    start = time.time()
    agent.create_file(setup_sandbox / "s_new.txt", "content")
    results["create_file"] = time.time() - start

    start = time.time()
    agent.rename_file(setup_sandbox / "s_new.txt", "s_renamed.txt")
    results["rename_file"] = time.time() - start

    start = time.time()
    agent.delete_file(f, confirmed=True)
    results["delete_file"] = time.time() - start

    print("\n  File Operations (limit: 3s):")
    for op, elapsed in results.items():
        status = "✅" if elapsed <= 3.0 else "❌"
        print(f"  {status} {op}: {elapsed:.3f}s")

    print("\n  All limits from proposal:")
    print("  - Simple operations : <= 3s")
    print("  - RAG index build   : <= 2 min")
    print("  - RAG query         : <= 10s")
    print("="*50)