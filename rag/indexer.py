"""
rag/indexer.py - Text Indexer for AI-FileFlow
Splits documents into chunks and builds a FAISS vector index.
Uses sentence-transformers for embeddings (runs fully locally).
"""

import pickle
import numpy as np
from pathlib import Path
from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    FAISS_INDEX_PATH,
    SUPPORTED_EXTENSIONS
)


# ============================================================
# Singleton: load the embedding model once for the entire process
# ============================================================
_EMBEDDING_MODEL = None

def _get_embedding_model():
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        from sentence_transformers import SentenceTransformer
        print("[*] Loading embedding model (all-MiniLM-L6-v2)...")
        _EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        print("[+] Embedding model loaded.")
    return _EMBEDDING_MODEL


class Indexer:

    def __init__(self):
        self.index = None
        self.chunks = []           # list of {"text", "source", "chunk_id"}
        self._next_id = 0
        self.embedding_model = _get_embedding_model()

    # ============================================================
    # Split text into overlapping chunks
    # ============================================================
    def _split_text(self, text: str, source: str) -> list:
        chunks = []
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "text":     chunk_text,
                    "source":   source,
                    "chunk_id": 0   # assigned later by caller
                })
            start += CHUNK_SIZE - CHUNK_OVERLAP
        return chunks

    # ============================================================
    # Embed a list of texts
    # ============================================================
    def _embed(self, texts: list) -> np.ndarray:
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=False,
            batch_size=32,
            convert_to_numpy=True
        )
        return embeddings.astype("float32")

    # ============================================================
    # Index a single document (queues for build_index)
    # ============================================================
    def index_document(self, text: str, source: str):
        new_chunks = self._split_text(text, source)
        for chunk in new_chunks:
            chunk["chunk_id"] = self._next_id
            self._next_id += 1
        self.chunks.extend(new_chunks)
        print(f"[+] Queued {len(new_chunks)} chunks from: {Path(source).name}")

    # ============================================================
    # Index multiple documents from reader results
    # ============================================================
    def index_documents(self, reader_results: list):
        count = 0
        for result in reader_results:
            if result["success"] and result["text"]:
                self.index_document(result["text"], result["path"])
                count += 1
            else:
                print(f"[!] Skipped: {result['name']} — {result.get('error', 'empty')}")
        print(f"\n[*] Total documents queued: {count}")

    # ============================================================
    # Build FAISS index from queued chunks (always IndexIDMap2)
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

        texts      = [c["text"] for c in self.chunks]
        embeddings = self._embed(texts)
        dim        = embeddings.shape[1]

        base_index = faiss.IndexFlatL2(dim)
        self.index = faiss.IndexIDMap2(base_index)

        ids = np.array([c["chunk_id"] for c in self.chunks], dtype="int64")
        self.index.add_with_ids(embeddings, ids)
        self._next_id = int(ids.max()) + 1 if len(ids) > 0 else 0

        print(f"[+] FAISS index built: {self.index.ntotal} vectors, dim={dim}")

    # ============================================================
    # Incremental: add a single document to the existing index
    # ============================================================
    def add_document(self, text: str, source: str):
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu not installed.")

        if self.index is None:
            self.index_document(text, source)
            self.build_index()
            return

        new_chunks_raw = self._split_text(text, source)
        if not new_chunks_raw:
            print(f"[!] No content to index for: {Path(source).name}")
            return

        new_chunks = []
        new_ids    = []
        for chunk in new_chunks_raw:
            chunk["chunk_id"] = self._next_id
            new_chunks.append(chunk)
            new_ids.append(self._next_id)
            self._next_id += 1

        embeddings = self._embed([c["text"] for c in new_chunks])
        ids        = np.array(new_ids, dtype="int64")
        self.index.add_with_ids(embeddings, ids)
        self.chunks.extend(new_chunks)

        print(f"[+] Added {len(new_chunks)} chunk(s) from: {Path(source).name} "
              f"(index now {self.index.ntotal} vectors)")

    # ============================================================
    # Incremental: remove all chunks belonging to a source path
    # ============================================================
    def remove_document(self, source: str):
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu not installed.")

        source   = str(source)
        matching = [c for c in self.chunks if c["source"] == source]

        if not matching:
            print(f"[!] No indexed chunks found for: {Path(source).name}")
            return

        ids_to_remove = np.array([c["chunk_id"] for c in matching], dtype="int64")

        if self.index is not None:
            selector = faiss.IDSelectorBatch(ids_to_remove)
            removed  = self.index.remove_ids(selector)
            print(f"[-] Removed {removed} vector(s) for: {Path(source).name}")

        self.chunks = [c for c in self.chunks if c["source"] != source]

    # ============================================================
    # Incremental: update (remove old + add new) for a source path
    # ============================================================
    def update_document(self, text: str, source: str, old_source: str = None):
        self.remove_document(old_source or source)
        self.add_document(text, source)

    # ============================================================
    # Save index to disk
    # ============================================================
    def save(self, path: Path = None):
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu not installed.")

        save_path = Path(path or FAISS_INDEX_PATH)
        save_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(save_path / "index.faiss"))
        with open(save_path / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        print(f"[+] Index saved to: {save_path}")

    # ============================================================
    # Load index from disk — auto-upgrade to IndexIDMap2 if needed
    # ============================================================
    def load(self, path: Path = None):
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu not installed.")

        load_path   = Path(path or FAISS_INDEX_PATH)
        index_file  = load_path / "index.faiss"
        chunks_file = load_path / "chunks.pkl"

        if not index_file.exists() or not chunks_file.exists():
            print("[!] No saved index found. Build one first.")
            return False

        loaded = faiss.read_index(str(index_file))

        with open(chunks_file, "rb") as f:
            self.chunks = pickle.load(f)

        # ── Auto-upgrade: if the saved index is a plain IndexFlatL2
        #    (old format), wrap it in IndexIDMap2 and re-add with IDs.
        #    This prevents crashes when calling add_with_ids / remove_ids.
        if not isinstance(loaded, faiss.IndexIDMap2):
            print("[*] Old index format detected — upgrading to IndexIDMap2...")
            dim        = loaded.d
            # Re-embed from chunks (no disk I/O for files, just re-embed text)
            texts      = [c["text"] for c in self.chunks]
            embeddings = self._embed(texts)
            base       = faiss.IndexFlatL2(dim)
            self.index = faiss.IndexIDMap2(base)
            # Assign fresh sequential IDs if chunk_ids are all 0 (old format)
            existing_ids = [c["chunk_id"] for c in self.chunks]
            if len(set(existing_ids)) == 1:  # all same → old per-file numbering
                for i, chunk in enumerate(self.chunks):
                    chunk["chunk_id"] = i
                existing_ids = list(range(len(self.chunks)))
            ids = np.array(existing_ids, dtype="int64")
            self.index.add_with_ids(embeddings, ids)
            self._next_id = int(ids.max()) + 1 if len(ids) > 0 else 0
            # Save the upgraded index back to disk
            self.save(load_path)
            print(f"[+] Index upgraded and saved: {self.index.ntotal} vectors")
        else:
            self.index    = loaded
            existing_ids  = [c["chunk_id"] for c in self.chunks]
            self._next_id = (max(existing_ids) + 1) if existing_ids else 0
            print(f"[+] Index loaded: {self.index.ntotal} vectors, {len(self.chunks)} chunks")

        return True

    # ============================================================
    # Search: return top-k chunks with their source paths
    # ============================================================
    def search(self, query: str, top_k: int = 5) -> list:
        if not self.is_ready():
            return []

        query_vec          = self._embed([query])
        distances, indices = self.index.search(query_vec, top_k)
        id_to_chunk        = {c["chunk_id"]: c for c in self.chunks}

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            chunk = id_to_chunk.get(int(idx))
            if chunk:
                results.append({
                    "text":   chunk["text"],
                    "source": chunk["source"],
                    "path":   chunk["source"],
                    "score":  float(dist),
                })
        return results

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
            "total_chunks":    len(self.chunks),
            "total_documents": len(sources),
            "indexed_files":   [Path(s).name for s in sources],
            "index_ready":     self.is_ready()
        }


# ============================================================
# Direct test
# ============================================================
if __name__ == "__main__":
    from config import DEFAULT_SANDBOX, ensure_sandbox_exists
    from rag.reader import FileReader

    ensure_sandbox_exists()

    (DEFAULT_SANDBOX / "doc1.txt").write_text(
        "AI-FileFlow is a smart file manager. "
        "It uses Claude API to understand natural language commands.",
        encoding="utf-8"
    )
    (DEFAULT_SANDBOX / "doc2.txt").write_text(
        "The RAG system allows you to chat with your documents. "
        "It splits files into chunks, embeds them, and uses FAISS for search.",
        encoding="utf-8"
    )

    reader  = FileReader()
    results = reader.read_folder(DEFAULT_SANDBOX)

    indexer = Indexer()
    indexer.index_documents(results)
    indexer.build_index()
    indexer.save()

    hits = indexer.search("smart file manager", top_k=3)
    print("\n[SEARCH RESULTS]")
    for h in hits:
        print(f"  path : {h['path']}")
        print(f"  score: {h['score']:.4f}")
        print(f"  text : {h['text'][:80]}")
        print()

    stats = indexer.get_stats()
    print(f"[STATS] {stats['total_chunks']} chunks, {stats['total_documents']} files")

    (DEFAULT_SANDBOX / "doc1.txt").unlink()
    (DEFAULT_SANDBOX / "doc2.txt").unlink()