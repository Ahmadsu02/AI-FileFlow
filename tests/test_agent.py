"""
tests/test_agent.py - Unit tests for FileAgent
Tests: create_file, append, overwrite, rename, smart_rename,
       move, copy, delete, find_files_advanced, batch_operation, undo
"""

import pytest
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from core.sandbox import Sandbox, SandboxViolation
from core.file_agent import FileAgent
from config import DEFAULT_SANDBOX, ensure_sandbox_exists

# ============================================================
# Fixtures
# ============================================================
@pytest.fixture(autouse=True)
def setup_sandbox():
    """Create sandbox before each test, clean up after."""
    ensure_sandbox_exists()
    test_dir = DEFAULT_SANDBOX / "test_tmp"
    test_dir.mkdir(exist_ok=True)
    yield test_dir
    # Cleanup
    import shutil
    if test_dir.exists():
        shutil.rmtree(str(test_dir))


@pytest.fixture
def agent():
    sb = Sandbox()
    return FileAgent(sb)


@pytest.fixture
def sample_file(setup_sandbox):
    """Create a sample text file for testing."""
    f = setup_sandbox / "sample.txt"
    f.write_text("This is a sample file for testing AI-FileFlow.", encoding="utf-8")
    return f


# ============================================================
# Tests: create_file
# ============================================================
def test_create_file(agent, setup_sandbox):
    path = setup_sandbox / "new_file.txt"
    result = agent.create_file(path, "Hello World")
    assert result.exists()
    assert result.read_text(encoding="utf-8") == "Hello World"


def test_create_file_empty(agent, setup_sandbox):
    path = setup_sandbox / "empty.txt"
    result = agent.create_file(path)
    assert result.exists()
    assert result.read_text(encoding="utf-8") == ""


def test_create_file_conflict_raises(agent, setup_sandbox):
    """Creating a file where one already exists should raise FileConflictError."""
    from core.file_agent import FileConflictError
    path = setup_sandbox / "conflict_test.txt"
    agent.create_file(path, "First content")
    with pytest.raises(FileConflictError):
        agent.create_file(path, "Second content")


def test_create_file_replace(agent, setup_sandbox):
    """on_conflict='replace' should overwrite silently."""
    path = setup_sandbox / "replace_test.txt"
    agent.create_file(path, "First content")
    agent.create_file(path, "Second content", on_conflict="replace")
    assert path.read_text(encoding="utf-8") == "Second content"


def test_create_file_rename(agent, setup_sandbox):
    """on_conflict='rename' should create file with (2) suffix."""
    path = setup_sandbox / "rename_conflict.txt"
    agent.create_file(path, "Original")
    result = agent.create_file(path, "Duplicate", on_conflict="rename")
    assert result.name == "rename_conflict (2).txt"
    assert result.exists()
    assert path.exists()  # original still there

# ============================================================
# Tests: append_to_file
# ============================================================
def test_append_to_file(agent, sample_file):
    agent.append_to_file(sample_file, "Appended line.")
    content = sample_file.read_text(encoding="utf-8")
    assert "Appended line." in content


def test_append_to_nonexistent_file(agent, setup_sandbox):
    path = setup_sandbox / "ghost.txt"
    with pytest.raises(FileNotFoundError):
        agent.append_to_file(path, "Should fail")


# ============================================================
# Tests: overwrite_file
# ============================================================
def test_overwrite_file(agent, sample_file):
    agent.overwrite_file(sample_file, "Brand new content.")
    assert sample_file.read_text(encoding="utf-8") == "Brand new content."


def test_overwrite_nonexistent_file(agent, setup_sandbox):
    path = setup_sandbox / "ghost.txt"
    with pytest.raises(FileNotFoundError):
        agent.overwrite_file(path, "Should fail")


# ============================================================
# Tests: rename_file
# ============================================================
def test_rename_file(agent, sample_file):
    new_path = agent.rename_file(sample_file, "renamed.txt")
    assert new_path.exists()
    assert new_path.name == "renamed.txt"
    assert not sample_file.exists()


def test_rename_keeps_extension(agent, sample_file):
    new_path = agent.rename_file(sample_file, "no_extension")
    assert new_path.suffix == ".txt"


# ============================================================
# Tests: move_file
# ============================================================
def test_move_file(agent, sample_file, setup_sandbox):
    dest_dir = setup_sandbox / "moved"
    dest_dir.mkdir()
    new_path = agent.move_file(sample_file, dest_dir)
    assert new_path.exists()
    assert not sample_file.exists()


# ============================================================
# Tests: copy_file
# ============================================================
def test_copy_file(agent, sample_file, setup_sandbox):
    dest = setup_sandbox / "copy.txt"
    new_path = agent.copy_file(sample_file, dest)
    assert new_path.exists()
    assert sample_file.exists()  # original still exists
    assert new_path.read_text(encoding="utf-8") == sample_file.read_text(encoding="utf-8")


# ============================================================
# Tests: delete_file
# ============================================================
def test_delete_requires_confirmation(agent, sample_file):
    result = agent.delete_file(sample_file, confirmed=False)
    assert result == False
    assert sample_file.exists()  # file still exists


def test_delete_with_confirmation(agent, sample_file):
    result = agent.delete_file(sample_file, confirmed=True)
    assert result == True
    assert not sample_file.exists()


# ============================================================
# Tests: find_files_advanced
# ============================================================
def test_find_by_extension(agent, setup_sandbox):
    (setup_sandbox / "a.txt").write_text("a", encoding="utf-8")
    (setup_sandbox / "b.pdf").write_text("b", encoding="utf-8")
    results = agent.find_files_advanced(setup_sandbox, extension=".txt")
    names = [f.name for f in results]
    assert "a.txt" in names
    assert "b.pdf" not in names


def test_find_by_name_contains(agent, setup_sandbox):
    (setup_sandbox / "invoice_jan.txt").write_text("x", encoding="utf-8")
    (setup_sandbox / "report.txt").write_text("x", encoding="utf-8")
    results = agent.find_files_advanced(setup_sandbox, name_contains="invoice")
    names = [f.name for f in results]
    assert "invoice_jan.txt" in names
    assert "report.txt" not in names


def test_find_by_max_size(agent, setup_sandbox):
    small = setup_sandbox / "small.txt"
    small.write_text("hi", encoding="utf-8")
    results = agent.find_files_advanced(setup_sandbox, max_size_kb=1)
    assert small in results


# ============================================================
# Tests: batch_operation
# ============================================================
def test_batch_list(agent, setup_sandbox):
    (setup_sandbox / "x.txt").write_text("x", encoding="utf-8")
    (setup_sandbox / "y.txt").write_text("y", encoding="utf-8")
    result = agent.batch_operation(setup_sandbox, operation="list", extension=".txt")
    assert result["count"] >= 2


def test_batch_delete(agent, setup_sandbox):
    (setup_sandbox / "del1.txt").write_text("x", encoding="utf-8")
    (setup_sandbox / "del2.txt").write_text("y", encoding="utf-8")
    result = agent.batch_operation(
        setup_sandbox, operation="delete",
        extension=".txt", confirmed=True
    )
    assert result["count"] >= 2
    assert not (setup_sandbox / "del1.txt").exists()


def test_batch_move(agent, setup_sandbox):
    (setup_sandbox / "mv1.txt").write_text("x", encoding="utf-8")
    dest = setup_sandbox / "moved_folder"
    result = agent.batch_operation(
        setup_sandbox, operation="move",
        extension=".txt", destination=str(dest)
    )
    assert result["count"] >= 1
    assert (dest / "mv1.txt").exists()


# ============================================================
# Tests: sandbox security
# ============================================================
def test_sandbox_blocks_outside_path(agent):
    with pytest.raises(SandboxViolation):
        agent.list_folder("C:/Windows/System32")


def test_sandbox_blocks_forbidden_name(agent):
    with pytest.raises(SandboxViolation):
        agent.list_folder(DEFAULT_SANDBOX / "__pycache__")


# ============================================================
# Tests: undo
# ============================================================
def test_undo_rename(agent, sample_file):
    original_name = sample_file.name
    new_path = agent.rename_file(sample_file, "renamed_for_undo.txt")
    assert new_path.exists()

    history = agent.undo_manager.get_history()
    assert len(history) > 0

    result = agent.undo_manager.undo(history[0]["id"])
    assert result["success"]
    assert (sample_file.parent / original_name).exists()


def test_undo_delete(agent, sample_file):
    agent.delete_file(sample_file, confirmed=True)
    assert not sample_file.exists()

    history = agent.undo_manager.get_history()
    result = agent.undo_manager.undo(history[0]["id"])
    assert result["success"]
    assert sample_file.exists()


def test_undo_create(agent, setup_sandbox):
    path = setup_sandbox / "undo_create.txt"
    agent.create_file(path, "temp content")
    assert path.exists()

    history = agent.undo_manager.get_history()
    result = agent.undo_manager.undo(history[0]["id"])
    assert result["success"]
    assert not path.exists()

# ============================================================
# Tests: RAG re-index after operations
# ============================================================
@pytest.fixture
def indexed_agent(setup_sandbox):
    """Agent with a pre-built index."""
    from rag.reader import FileReader
    from rag.indexer import Indexer
    from rag.retriever import Retriever

    # Create sample files
    (setup_sandbox / "index_test.txt").write_text(
        "This document talks about project deadlines and milestones.",
        encoding="utf-8"
    )

    # Build index
    reader = FileReader()
    results = reader.read_folder(setup_sandbox)
    indexer = Indexer()
    indexer.index_documents(results)
    indexer.build_index()

    sb = Sandbox()
    agent = FileAgent(sb)
    return agent, indexer, setup_sandbox


def test_index_updates_after_create(indexed_agent):
    agent, indexer, test_dir = indexed_agent
    new_file = test_dir / "new_doc.txt"
    agent.create_file(new_file, "Budget report for Q1 2024.")

    # Re-index manually (simulating plan_executor behavior)
    from rag.reader import FileReader
    reader = FileReader()
    results = reader.read_folder(test_dir)
    indexer.chunks = []
    indexer.index = None
    indexer.index_documents(results)
    indexer.build_index()

    sources = [c["source"] for c in indexer.chunks]
    assert any("new_doc.txt" in s for s in sources)


def test_index_updates_after_rename(indexed_agent):
    agent, indexer, test_dir = indexed_agent
    original = test_dir / "index_test.txt"
    new_path = agent.rename_file(original, "renamed_index_test.txt")

    # Re-index
    from rag.reader import FileReader
    reader = FileReader()
    results = reader.read_folder(test_dir)
    indexer.chunks = []
    indexer.index = None
    indexer.index_documents(results)
    indexer.build_index()

    sources = [c["source"] for c in indexer.chunks]
    assert any("renamed_index_test.txt" in s for s in sources)
    assert not any("index_test.txt" in s and "renamed" not in s for s in sources)


def test_index_updates_after_delete(indexed_agent):
    agent, indexer, test_dir = indexed_agent
    target = test_dir / "index_test.txt"
    agent.delete_file(target, confirmed=True)

    # Re-index
    from rag.reader import FileReader
    reader = FileReader()
    results = reader.read_folder(test_dir)
    indexer.chunks = []
    indexer.index = None
    indexer.index_documents(results)
    indexer.build_index()

    sources = [c["source"] for c in indexer.chunks]
    assert not any("index_test.txt" in s for s in sources)


def test_index_updates_after_move(indexed_agent):
    agent, indexer, test_dir = indexed_agent
    original = test_dir / "index_test.txt"
    dest_dir = test_dir / "moved_docs"
    dest_dir.mkdir()
    agent.move_file(original, dest_dir)

    # Re-index
    from rag.reader import FileReader
    reader = FileReader()
    results = reader.read_folder(test_dir)
    indexer.chunks = []
    indexer.index = None
    indexer.index_documents(results)
    indexer.build_index()

    sources = [c["source"] for c in indexer.chunks]
    assert any("moved_docs" in s for s in sources)


def test_index_updates_after_undo(indexed_agent):
    agent, indexer, test_dir = indexed_agent
    target = test_dir / "index_test.txt"

    # Delete then undo
    agent.delete_file(target, confirmed=True)
    assert not target.exists()

    history = agent.undo_manager.get_history()
    result = agent.undo_manager.undo(history[0]["id"])
    assert result["success"]
    assert target.exists()

    # Re-index
    from rag.reader import FileReader
    reader = FileReader()
    results = reader.read_folder(test_dir)
    indexer.chunks = []
    indexer.index = None
    indexer.index_documents(results)
    indexer.build_index()

    sources = [c["source"] for c in indexer.chunks]
    assert any("index_test.txt" in s for s in sources)
# ============================================================
# Tests: convert_pdf_to_docx
# ============================================================
def test_convert_pdf_creates_docx(agent, setup_sandbox):
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph
        from reportlab.lib.styles import getSampleStyleSheet

        pdf_path = setup_sandbox / "test_convert.pdf"
        doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
        doc.build([Paragraph("Hello World", getSampleStyleSheet()["Normal"])])

        result = agent.convert_pdf_to_docx(pdf_path)
        assert result.exists()
        assert result.suffix == ".docx"
        assert result.stem == "test_convert"

def test_convert_pdf_custom_output(agent, setup_sandbox):
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph
        from reportlab.lib.styles import getSampleStyleSheet

        pdf_path = setup_sandbox / "test_convert2.pdf"
        out_path = setup_sandbox / "custom_output.docx"
        doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
        doc.build([Paragraph("Custom output test", getSampleStyleSheet()["Normal"])])

        result = agent.convert_pdf_to_docx(pdf_path, out_path)
        assert result == out_path
        assert result.exists()

def test_convert_non_pdf_raises(agent, setup_sandbox):
        txt = setup_sandbox / "not_a_pdf.txt"
        txt.write_text("hello", encoding="utf-8")
        with pytest.raises(ValueError):
            agent.convert_pdf_to_docx(txt)

def test_convert_missing_file_raises(agent, setup_sandbox):
        with pytest.raises(FileNotFoundError):
            agent.convert_pdf_to_docx(setup_sandbox / "ghost.pdf")

# ============================================================
# Tests: preview_file
# ============================================================
def test_preview_file_returns_content(agent, sample_file):
        result = agent.preview_file(sample_file)
        assert result["name"] == sample_file.name
        assert result["content"] != ""
        assert result["truncated"] == False

def test_preview_file_truncation(agent, setup_sandbox):
        big = setup_sandbox / "big.txt"
        big.write_text("x" * 5000, encoding="utf-8")
        result = agent.preview_file(big)
        assert result["truncated"] == True
        assert len(result["content"]) == 2000
        assert result["total_chars"] == 5000

def test_preview_missing_file_raises(agent, setup_sandbox):
    with pytest.raises(FileNotFoundError):
        agent.preview_file(setup_sandbox / "ghost.txt")

# ============================================================
# Tests: fuzzy matching & conflict resolution
# ============================================================
def test_fuzzy_match_suggests_correct_file(agent, setup_sandbox):
    """Typo in filename should trigger fuzzy suggestion, not generic error."""
    (setup_sandbox / "computer.txt").write_text("content", encoding="utf-8")
    with pytest.raises(FileNotFoundError) as exc_info:
        agent.preview_file(setup_sandbox / "compter.txt")
    assert "Did you mean" in str(exc_info.value)


def test_ambiguous_file_raises(agent, setup_sandbox):
    """Same filename in two subfolders should raise AmbiguousFileError."""
    from core.file_agent import AmbiguousFileError
    sub1 = setup_sandbox / "sub1"; sub1.mkdir()
    sub2 = setup_sandbox / "sub2"; sub2.mkdir()
    (sub1 / "data.txt").write_text("a", encoding="utf-8")
    (sub2 / "data.txt").write_text("b", encoding="utf-8")
    with pytest.raises(AmbiguousFileError):
        agent.preview_file(setup_sandbox / "data.txt")


def test_forbidden_filename_chars(agent, setup_sandbox):
    """Filename with forbidden Windows characters should raise ValueError."""
    from core.file_agent import FileConflictError
    with pytest.raises(ValueError):
        agent.create_file(setup_sandbox / "bad:name.txt", "content")


def test_conflict_resolution_numbering(agent, setup_sandbox):
    """_resolve_conflict should increment: (2), (3), (4)..."""
    base = setup_sandbox / "file.txt"
    base.write_text("original", encoding="utf-8")
    (setup_sandbox / "file (2).txt").write_text("second", encoding="utf-8")
    result = agent._resolve_conflict(base)
    assert result.name == "file (3).txt"

# ============================================================
# Tests: PermissionError (file lock)
# ============================================================
def test_permission_error_message(agent, setup_sandbox, monkeypatch):
    """PermissionError should include friendly message about open files."""
    import shutil as _shutil
    f = setup_sandbox / "locked.txt"
    f.write_text("locked", encoding="utf-8")
    dest = setup_sandbox / "dest"
    dest.mkdir()

    def mock_move(*args, **kwargs):
        raise PermissionError("Access denied")

    monkeypatch.setattr(_shutil, "move", mock_move)
    with pytest.raises(PermissionError) as exc_info:
        agent.move_file(f, dest)
    assert "open in another program" in str(exc_info.value)