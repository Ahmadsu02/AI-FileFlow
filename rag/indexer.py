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
        self.chunks = []
        self._next_id = 0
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
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu not installed.\nRun: pip install faiss-cpu")

        if not self.chunks:
            print("[!] No chunks to index. Add documents first.")
            return

        print(f"\n[*] Building FAISS index for {len(self.chunks)} chunks...")

        texts = [c["text"] for c in self.chunks]
        embeddings = self._embed(texts)
        dim = embeddings.shape[1]

        base_index = faiss.IndexFlatL2(dim)
        self.index = faiss.IndexIDMap2(base_index)

        ids = np.array([c["chunk_id"] for c in self.chunks], dtype="int64")
        self.index.add_with_ids(embeddings, ids)

        # Track the next available chunk_id for future incremental adds
        self._next_id = int(ids.max()) + 1 if len(ids) > 0 else 0

        print(f"[+] FAISS index built: {self.index.ntotal} vectors, dim={dim}")

    # ============================================================
    # Incremental: add a single document to the existing index
    # ============================================================
    def add_document(self, text: str, source: str):
        """
        Embeds and adds chunks for ONE new file to the existing index,
        without rebuilding or re-embedding anything else.
        """
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu not installed.")

        if self.index is None:
            # No index yet — fall back to full build
            self.index_document(text, source)
            self.build_index()
            return

        if not hasattr(self, "_next_id"):
            existing_ids = [c["chunk_id"] for c in self.chunks]
            self._next_id = (max(existing_ids) + 1) if existing_ids else 0

        new_chunks_raw = self._split_text(text, source)
        if not new_chunks_raw:
            print(f"[!] No content to index for: {Path(source).name}")
            return

        new_chunks = []
        new_ids = []
        for chunk in new_chunks_raw:
            chunk["chunk_id"] = self._next_id
            new_chunks.append(chunk)
            new_ids.append(self._next_id)
            self._next_id += 1

        texts = [c["text"] for c in new_chunks]
        embeddings = self._embed(texts)
        ids = np.array(new_ids, dtype="int64")

        self.index.add_with_ids(embeddings, ids)
        self.chunks.extend(new_chunks)

        print(f"[+] Added {len(new_chunks)} chunk(s) from: {Path(source).name} "
              f"(index now {self.index.ntotal} vectors)")

    # ============================================================
    # Incremental: remove all chunks belonging to a source path
    # ============================================================
    def remove_document(self, source: str):
        """
        Removes all chunks for the given source path from both
        self.chunks and the FAISS index, using IndexIDMap2.remove_ids.
        No re-embedding needed.
        """
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu not installed.")

        source = str(source)
        matching = [c for c in self.chunks if c["source"] == source]

        if not matching:
            print(f"[!] No indexed chunks found for: {Path(source).name}")
            return

        ids_to_remove = np.array([c["chunk_id"] for c in matching], dtype="int64")

        if self.index is not None:
            selector = faiss.IDSelectorBatch(ids_to_remove)
            removed = self.index.remove_ids(selector)
            print(f"[-] Removed {removed} vector(s) for: {Path(source).name}")

        self.chunks = [c for c in self.chunks if c["source"] != source]

    # ============================================================
    # Incremental: update (remove old + add new) for a source path
    # ============================================================
    def update_document(self, text: str, source: str, old_source: str = None):
        """
        Updates the index for a file that was modified, renamed, or moved.
        old_source: the previous path (if the path changed), otherwise
                    defaults to `source`.
        """
        self.remove_document(old_source or source)
        self.add_document(text, source)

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
        existing_ids = [c["chunk_id"] for c in self.chunks]
        self._next_id = (max(existing_ids) + 1) if existing_ids else 0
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