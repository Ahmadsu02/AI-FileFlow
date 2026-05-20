"""
rag/indexer.py - Text Indexer for AI-FileFlow
Splits documents into chunks and builds a FAISS vector index.
Uses sentence-transformers for embeddings (runs fully locally).
"""

import json
import pickle
import numpy as np
from pathlib import Path
from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    FAISS_INDEX_PATH,
    SUPPORTED_EXTENSIONS
)


class Indexer:

    def __init__(self):
        self.index = None          # FAISS index
        self.chunks = []           # list of {"text": ..., "source": ..., "chunk_id": ...}
        self.embedding_model = None
        self._load_embedding_model()

    # ============================================================
    # Load embedding model (local, no API needed)
    # ============================================================
    def _load_embedding_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            print("[*] Loading embedding model (all-MiniLM-L6-v2)...")
            self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
            print("[+] Embedding model loaded.")
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed.\n"
                "Run: pip install sentence-transformers"
            )

    # ============================================================
    # Split text into overlapping chunks
    # ============================================================
    def _split_text(self, text: str, source: str) -> list:
        """
        Splits text into chunks of CHUNK_SIZE characters
        with CHUNK_OVERLAP overlap between chunks.
        """
        chunks = []
        start = 0
        chunk_id = 0

        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "source": source,
                    "chunk_id": chunk_id
                })
                chunk_id += 1

            start += CHUNK_SIZE - CHUNK_OVERLAP

        return chunks

    # ============================================================
    # Embed a list of texts
    # ============================================================
    def _embed(self, texts: list) -> np.ndarray:
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        return embeddings.astype("float32")

    # ============================================================
    # Index a single document
    # ============================================================
    def index_document(self, text: str, source: str):
        """
        Adds a single document to the index.
        Call build_index() after adding all documents.
        """
        new_chunks = self._split_text(text, source)
        self.chunks.extend(new_chunks)
        print(f"[+] Queued {len(new_chunks)} chunks from: {Path(source).name}")

    # ============================================================
    # Index multiple documents from reader results
    # ============================================================
    def index_documents(self, reader_results: list):
        """
        Takes a list of results from FileReader.read_folder()
        and queues all successful ones for indexing.
        """
        count = 0
        for result in reader_results:
            if result["success"] and result["text"]:
                self.index_document(result["text"], result["path"])
                count += 1
            else:
                print(f"[!] Skipped: {result['name']} — {result.get('error', 'empty')}")

        print(f"\n[*] Total documents queued: {count}")

    # ============================================================
    # Build FAISS index from queued chunks
    # ============================================================
    def build_index(self):
        """
        Embeds all queued chunks and builds the FAISS index.
        Must be called after index_document() / index_documents().
        """
        try:
            import faiss
        except ImportError:
            raise ImportError(
                "faiss-cpu not installed.\n"
                "Run: pip install faiss-cpu"
            )

        if not self.chunks:
            print("[!] No chunks to index. Add documents first.")
            return

        print(f"\n[*] Building FAISS index for {len(self.chunks)} chunks...")

        texts = [c["text"] for c in self.chunks]
        embeddings = self._embed(texts)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

        print(f"[+] FAISS index built: {self.index.ntotal} vectors, dim={dim}")

    # ============================================================
    # Save index to disk
    # ============================================================
    def save(self, path: Path = None):
        """Save FAISS index + chunks metadata to disk."""
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu not installed.")

        save_path = Path(path or FAISS_INDEX_PATH)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, str(save_path / "index.faiss"))

        # Save chunks metadata
        with open(save_path / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

        print(f"[+] Index saved to: {save_path}")

    # ============================================================
    # Load index from disk
    # ============================================================
    def load(self, path: Path = None):
        """Load FAISS index + chunks metadata from disk."""
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu not installed.")

        load_path = Path(path or FAISS_INDEX_PATH)

        index_file = load_path / "index.faiss"
        chunks_file = load_path / "chunks.pkl"

        if not index_file.exists() or not chunks_file.exists():
            print("[!] No saved index found. Build one first.")
            return False

        self.index = faiss.read_index(str(index_file))

        with open(chunks_file, "rb") as f:
            self.chunks = pickle.load(f)

        print(f"[+] Index loaded: {self.index.ntotal} vectors, {len(self.chunks)} chunks")
        return True

    # ============================================================
    # Check if index is ready
    # ============================================================
    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    # ============================================================
    # Get index stats
    # ============================================================
    def get_stats(self) -> dict:
        sources = list(set(c["source"] for c in self.chunks))
        return {
            "total_chunks": len(self.chunks),
            "total_documents": len(sources),
            "indexed_files": [Path(s).name for s in sources],
            "index_ready": self.is_ready()
        }


# ============================================================
# Direct test
# ============================================================
if __name__ == "__main__":
    from config import DEFAULT_SANDBOX, ensure_sandbox_exists
    from rag.reader import FileReader

    ensure_sandbox_exists()

    # Create test files
    (DEFAULT_SANDBOX / "doc1.txt").write_text(
        "AI-FileFlow is a smart file manager. "
        "It uses Claude API to understand natural language commands. "
        "You can move, copy, delete and search files using plain text.",
        encoding="utf-8"
    )
    (DEFAULT_SANDBOX / "doc2.txt").write_text(
        "The RAG system allows you to chat with your documents. "
        "It splits files into chunks, embeds them, and uses FAISS for search. "
        "Results are sent to Claude for a final answer.",
        encoding="utf-8"
    )

    # Read files
    reader = FileReader()
    results = reader.read_folder(DEFAULT_SANDBOX)

    # Index
    indexer = Indexer()
    indexer.index_documents(results)
    indexer.build_index()

    # Save
    indexer.save()

    # Stats
    stats = indexer.get_stats()
    print(f"\n[STATS]")
    print(f"  Total chunks   : {stats['total_chunks']}")
    print(f"  Total documents: {stats['total_documents']}")
    print(f"  Files indexed  : {stats['indexed_files']}")

    # Cleanup test files
    (DEFAULT_SANDBOX / "doc1.txt").unlink()
    (DEFAULT_SANDBOX / "doc2.txt").unlink()